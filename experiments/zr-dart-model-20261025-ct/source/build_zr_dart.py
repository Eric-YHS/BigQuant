"""Embed completed causal v2 refits in the original 1:1:1.5 ensemble structure."""

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from build_round3_candidates import write_notebook
from import_zr_dart import import_parameters

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    text = '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
    if hashlib.sha256(text.encode()).hexdigest() != notebook['metadata']['gifp']['source_sha256']:
        raise ValueError('Notebook metadata source fingerprint differs from its code')
    return text


def function(text, name):
    matches = [node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError('Expected one '+name+' function')
    return ast.get_source_segment(text, matches[0])


def assignments(text, function_name):
    node = ast.parse(function(text, function_name)).body[0]
    return {item.targets[0].id: ast.literal_eval(item.value) for item in node.body if isinstance(item, ast.Assign)
            and isinstance(item.targets[0], ast.Name) and item.targets[0].id in ['FEATURES', 'SLOT_SQL']}


def validate_parameters(path, expected_sha256, algorithm, expected_features, strict_sha256):
    if sha(path) != expected_sha256:
        raise ValueError('Refit parameter fingerprint differs from the registered artifact')
    model = json.loads(Path(path).read_text(encoding='utf-8'))
    if model.get('status') != 'complete' or [item['seal'] for item in model['seals']] != [2024, 2025, 2026]:
        raise ValueError('Complete all three refit seals before candidate construction')
    if model['features'] != expected_features or model['component_weights'] != {'lin': 1., 'gb': 1.}:
        raise ValueError('Refit feature order or child-component combination differs')
    if model['num_boost_round'] != 120 or model['linear_ridge'] != 50.:
        raise ValueError('Refit construction differs from the registered v2 recipe')
    if algorithm in ['l2', 'fragment_l2']:
        if model['params']['objective'] != 'regression':
            raise ValueError('Expected the causal L2 refit')
        provenance = model['provenance']
    elif algorithm == 'dart':
        expected=dict(boosting_type='dart',drop_seed=7,drop_rate=.1,skip_drop=.5,max_drop=50,uniform_drop=False)
        if (model['params'].get('objective') != 'regression'
                or any(model['params'].get(key)!=value for key,value in expected.items())
                or model['params'].get('uniform_drop') is not False
                or model['provenance']['algorithm_change'] != expected):
            raise ValueError('Expected the fixed DART regression drop_seed=7 refit')
        provenance = model['provenance']['causal_training']
    elif algorithm == 'rank':
        if model['params']['objective'] != 'rank_xendcg' or 'label_gain' in model['params']:
            raise ValueError('Expected the fixed rank_xendcg refit')
        ranking = model['provenance']
        expected_ranking = dict(relevance_levels=7, minimum_group_size=30,
            group_key='feature origin timestamp',
            ranking_label='floor(7*(average_rank(y)-0.5)/group_size), clipped to 0..6')
        if any(ranking.get(key) != value for key, value in expected_ranking.items()):
            raise ValueError('Rank refit relevance or timestamp-group policy differs')
        if ranking.get('algorithm_change') != {'objective':'rank_xendcg'}:
            raise ValueError('Rank refit algorithm provenance differs')
        provenance = ranking['causal_training']
    else:
        raise ValueError('Supported refits are l2, extra_trees, fragment_l2 and rank')
    if provenance['sources']['strict']['sha256'] != strict_sha256:
        raise ValueError('Refit training strict feature source differs from the embedded implementation')
    if provenance['activation'] != 'seal_year_February_1' or provenance['exposure_lag_market_days'] != 2:
        raise ValueError('Refit model lacks the registered activation and lagged-risk provenance')
    if provenance['label_endpoint_condition'] != 'origin < seal_Jan1 and endpoint < seal_Jan1':
        raise ValueError('Refit label maturity policy differs')
    if algorithm == 'fragment_l2':
        if expected_features[-1] != 'frag_l5' or len(expected_features) != 74:
            raise ValueError('Expected the fixed original73 plus frag_l5 schema')
        if provenance.get('feature_formula') != 'log(dn_l5)-log(a_l5)-log(dn)+log(a); positive finite inputs':
            raise ValueError('Fragment model formula differs from the fixed inference feature')
        if len(model.get('feature_validity', [])) != 60:
            raise ValueError('Complete monthly fragmentation availability evidence first')
    for record in model['seals']:
        cutoff = pd.Timestamp(year=record['seal'], month=1, day=1)
        origin, endpoint, risk = [pd.Timestamp(record[key]) for key in ['latest_origin', 'latest_endpoint', 'latest_risk_source']]
        if record['cutoff'] != str(cutoff) or pd.Timestamp(record['available_from']) != pd.Timestamp(year=record['seal'], month=2, day=1):
            raise ValueError('Refit cutoff or activation date differs')
        if not risk < origin.normalize() < origin < endpoint < cutoff:
            raise ValueError('Refit training contains immature labels or risk sources')
        if (record['training_rows'] != sum(record['slot_training_rows']) or len(record['slot_training_rows']) != 16
                or min(record['slot_training_rows']) < 30):
            raise ValueError('Refit training sample audit is incomplete')
        if algorithm == 'rank':
            audit = record.get('ranking_audit', {})
            fields = ['training_rows','group_count','min_group_size','max_group_size',
                      'dropped_groups','dropped_rows','tied_groups']
            if any(not isinstance(audit.get(key), int) or isinstance(audit[key], bool) or audit[key] < 0 for key in fields):
                raise ValueError('Rank refit group audit is incomplete')
            if (audit.get('relevance_levels') != 7 or audit.get('minimum_group_size') != 30
                    or audit['group_count'] <= 0 or not 30 <= audit['min_group_size'] <= audit['max_group_size']
                    or audit['training_rows']+audit['dropped_rows'] != record['training_rows']
                    or not audit['group_count']*audit['min_group_size'] <= audit['training_rows'] <= audit['group_count']*audit['max_group_size']):
                raise ValueError('Rank refit groups differ from the registered mature sample')
            grades = audit.get('relevance_counts', [])
            if (len(grades) != 7 or any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in grades)
                    or sum(grades) != audit['training_rows']):
                raise ValueError('Rank refit relevance counts differ from its sample')
        weights = np.array([record['linear'][name] for name in expected_features])
        if weights.shape != (len(expected_features), 16) or not np.isfinite(weights).all() or not record['trees']:
            raise ValueError('Refit model parameters are incomplete')
        if not np.isfinite(record['tree_export_max_absolute_difference']) or record['tree_export_max_absolute_difference'] > 1e-8:
            raise ValueError('Refit tree export failed numerical equivalence')
        for tree in record['trees']:
            size = len(tree['feat'])
            if any(len(tree[name]) != size for name in ['thr', 'left', 'right']) or not tree['leaf']:
                raise ValueError('Malformed refit tree arrays')
            if any(not 0 <= feature < len(expected_features)+1 for feature in tree['feat']) or not np.isfinite(tree['thr']+tree['leaf']).all():
                raise ValueError('Invalid refit tree feature or numeric value')
            for child in tree['left']+tree['right']:
                if not (-len(tree['leaf']) <= child < size):
                    raise ValueError('Invalid refit tree child reference')
    return model


def inject_refit_components(full_source):
    tree = function(full_source, 'tree_components_main').replace('def tree_components_main(', 'def refit_components_main(', 1)
    def replace(old, new):
        nonlocal tree
        if tree.count(old) != 1:
            raise ValueError('Review the full-v3 component injection boundary')
        tree = tree.replace(old, new, 1)
    replace('    bar1m = datasources["bar1m"]',
            '    bar1m = datasources["bar1m"]\n    refit = load_refit_payload(REFIT_PAYLOAD)\n    refit_models = {item["seal"]: item for item in refit["seals"]}')
    replace("        CZ['book'] = np.full((P.T, P.N), np.nan)",
            "        CZ['book'] = np.full((P.T, P.N), np.nan)\n        CZ['v2lin'] = np.full((P.T, P.N), np.nan)\n        CZ['v2gb'] = np.full((P.T, P.N), np.nan)")
    replace("        Z = {k: np.nan_to_num(zscore(B[k])) for k in FEATURES}",
            """        Z = {k: np.nan_to_num(zscore(B[k])) for k in FEATURES}
        refit_panel = _Panel()
        refit_panel.S = normalize_refit_storage(P.S)
        for attribute in ['slots', 'inst', 'T', 'N', 'ti', 'ci']:
            setattr(refit_panel, attribute, getattr(P, attribute))
        refit_B = base_series(refit_panel)
        refit_feature_names = refit['features']
        if 'frag_l5' in refit_feature_names:
            refit_B['frag_l5'] = fragmentation_feature(*[refit_panel.mat(name, np.float64) for name in ['dn_l5','a_l5','dn','a']])
        refit_Z = {name: np.nan_to_num(zscore(refit_B[name])) for name in refit_feature_names}""")
    replace('            F[R] = acc', '''            F[R] = acc
            refit_X = np.column_stack([refit_Z[name][R][rr, nn] for name in refit_feature_names]+[slot_idx[R][rr]])
            linear_refit, tree_refit = predict_refit_components(refit_X, refit_feature_names, refit['features'], refit_models[int(sy)])
            for key, raw_prediction in [('v2lin', linear_refit), ('v2gb', tree_refit)]:
                prediction = np.full((len(R), P.N), np.nan)
                prediction[rr, nn] = raw_prediction
                CZ[key][R] = np.where(pr, np.nan_to_num(zscore(prediction)), np.nan)''')
    tree = tree.replace("'c_clf25', 'c_book'", "'c_clf25', 'c_book', 'c_v2lin', 'c_v2gb'")
    tree = tree.replace("'c_clf25','c_book'", "'c_clf25','c_book','c_v2lin','c_v2gb'")
    ast.parse(tree)
    return tree


def build(parameters, expected_sha256, algorithm, identity=None, full_tree=None, strict=None):
    if algorithm != 'dart':
        raise ValueError('This fixed extension constructs only the M047 DART model')
    if sha(parameters) != expected_sha256:
        raise ValueError('DART model fingerprint differs before evidence validation')
    import_parameters(parameters, baseline_path=ROOT/'experiments/zr-v2-clipped-fit-20261025-cd/parameters.json')
    identity = identity or {'l2': 'M041', 'dart': 'M047', 'fragment_l2': 'M043', 'rank': 'M044'}[algorithm]
    full_tree = Path(full_tree or ROOT/'notebooks/candidates/M036/factor.ipynb')
    strict = Path(strict or ROOT/'notebooks/candidates/M031/factor.ipynb')
    full_code, strict_code = code(full_tree), code(strict)
    full_spec = assignments(full_code, 'tree_components_main')
    if full_spec != assignments(strict_code, 'tree_components_main'):
        raise ValueError('Full-v3 and audited strict source differ in features or SLOT_SQL')
    v2 = ROOT/'team_factors/zr_v2_linear_gbdt/factor.ipynb'
    original = json.loads(v2.read_text(encoding='utf-8'))
    original_code = '\n'.join(''.join(cell['source']) for cell in original['cells'] if cell['cell_type'] == 'code')
    features = assignments(original_code, 'main')['FEATURES']
    if len(features) != 73 or any(name not in full_spec['FEATURES'] for name in features):
        raise ValueError('Original v2 feature catalogue is not a subset of the full feature matrix')
    if algorithm == 'fragment_l2':
        features = features+['frag_l5']
    model = validate_parameters(parameters, expected_sha256, algorithm, features, sha(strict))
    marker = '\n\n_base_main = main\n\n'
    if full_code.count(marker) != 1:
        raise ValueError('Review the frozen M008 base boundary')
    prefix = full_code.split(marker)[0]+marker
    helpers = (ROOT/'src/gifp_factor/zr_refit.py').read_text(encoding='utf-8')
    helper_code = '\n\n'.join(ast.get_source_segment(helpers, node) for node in ast.parse(helpers).body
                              if isinstance(node, (ast.Import, ast.FunctionDef)))
    payload = dict(features=model['features'], seals=[{key: value for key, value in record.items()
                   if key in ['seal', 'linear', 'trees']} for record in model['seals']])
    encoded = base64.b64encode(zlib.compress(json.dumps(payload, separators=(',', ':')).encode(), 9)).decode()
    source = prefix+helper_code+'\n\nREFIT_PAYLOAD = '+repr(encoded)+'\n\n'+inject_refit_components(full_code)+'''

def main(datasources, start_date, end_date):
    return refit_main(_base_main, refit_components_main, datasources, start_date, end_date)
'''
    ast.parse(source)
    title = {'l2': '因果73特征L2', 'dart': '因果73特征DART', 'fragment_l2': '因果74特征成交碎片化',
             'rank':'因果73特征截面排序'}[algorithm]
    write_notebook(identity, title+'重训与完整集成', source, {
        'kind': 'causal_v2_refit_full_v3_ensemble', 'algorithm': algorithm,
        'child_weights': {'full_v3': 1., 'M008': 1., 'refit_v2': 1.5},
        'full_tree_notebook_sha256': sha(full_tree), 'strict_notebook_sha256': sha(strict),
        'original_v2_notebook_sha256': sha(v2), 'refit_parameters_sha256': expected_sha256,
        'helper_sha256': hashlib.sha256(helpers.encode()).hexdigest(),
        'training_provenance': model['provenance'],
        'parameter_availability': 'seal_year_February_1', 'early_dates': 'cross_section_normalized_M008_fallback',
        'tree_lookback_calendar_days': 60, 'market_feature_queries': 'one query per chunk; original full-v3 and training-normalized refit feature maps',
        'refit_storage_precision': 'original build_panel3 KEEP64; other float64 aggregate fields converted to float32 before features',
        'refit_feature_count': len(features), 'refit_component_weights': model['component_weights'],
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parameters', required=True)
    parser.add_argument('--parameters-sha256', required=True)
    parser.add_argument('--algorithm', choices=['l2', 'dart', 'fragment_l2', 'rank'], required=True)
    parser.add_argument('--identity')
    parser.add_argument('--full-tree')
    parser.add_argument('--strict')
    args = parser.parse_args()
    build(args.parameters, args.parameters_sha256, args.algorithm, args.identity, args.full_tree, args.strict)
