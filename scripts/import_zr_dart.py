"""Validate sealed model exports and synchronize learned parameters and aggregates.

Raw market, label, training-row and factor arrays are not accepted. The complete
model export is copied byte-for-byte after schema and causal provenance checks.
"""

import argparse
import ast
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SEALS = (2024, 2025, 2026)
BASE_PARAMS = dict(objective='regression', learning_rate=.1, num_leaves=15,
    min_data_in_leaf=5000, feature_fraction=.7, bagging_fraction=.5, bagging_freq=1,
    lambda_l2=20., verbose=-1, seed=7, deterministic=True, force_row_wise=True)
FEATURE_FORMULA = 'log(dn_l5)-log(a_l5)-log(dn)+log(a); positive finite inputs'
SEAL_FIELDS = {'seal', 'cutoff', 'available_from', 'training_rows', 'slot_training_rows',
               'latest_origin', 'latest_endpoint', 'latest_risk_source', 'linear', 'trees',
               'tree_export_max_absolute_difference'}
MODEL_FIELDS = {'plan_id', 'status', 'provenance', 'features', 'seals', 'params',
                'num_boost_round', 'linear_ridge', 'component_weights', 'feature_validity'}
BASE_PROVENANCE = {'plan_sha256', 'script_sha256', 'sources', 'features', 'target',
    'label_endpoint_condition', 'activation', 'exposure_table', 'exposure_lag_market_days',
    'original_v2_exposure_lag_market_days', 'missing_risk_policy', 'feature_list_selection',
    'early_dates', 'feature_formula', 'target_standardization'}
HUBER_PROVENANCE = {'plan_sha256', 'script_sha256', 'causal_training', 'baseline_model_sha256',
    'baseline_trainer_sha256', 'cache_sha256', 'cache_manifest_sha256', 'algorithm_change',
    'linear_component', 'parameter_reference'}
RANK_PROVENANCE = HUBER_PROVENANCE | {'group_reference', 'ranking_label', 'relevance_levels',
                                    'group_key', 'minimum_group_size'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def positive_integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError('Expected a timestamp string')
    result = datetime.fromisoformat(value)
    if result.tzinfo is not None:
        raise ValueError('Training timestamps must use the registered naive market clock')
    return result


def original_feature_names(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    source = '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
    main = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    lists = [node.value for node in main.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == 'FEATURES' for target in node.targets)]
    if len(lists) != 1:
        raise ValueError('Expected one original v2 feature declaration')
    names = ast.literal_eval(lists[0])
    if len(names) != 73 or len(set(names)) != 73 or not all(isinstance(name, str) for name in names):
        raise ValueError('Expected the original 73 distinct feature names')
    return names


def verify_tree(tree, feature_count, max_leaves=15):
    if set(tree) != {'feat', 'thr', 'left', 'right', 'leaf'}:
        raise ValueError('Unexpected exported tree fields')
    if not all(isinstance(tree[key], list) for key in tree):
        raise ValueError('Expected tree arrays')
    splits = len(tree['feat'])
    leaves = len(tree['leaf'])
    if not 1 <= leaves <= max_leaves or leaves != splits + 1:
        raise ValueError('Invalid full binary tree dimensions')
    if not all(len(tree[key]) == splits for key in ('thr', 'left', 'right')):
        raise ValueError('Mismatched exported split arrays')
    if not all(isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= feature_count
               for value in tree['feat']):
        raise ValueError('Exported tree references an invalid feature or slot index')
    if not all(finite_number(value) for key in ('thr', 'leaf') for value in tree[key]):
        raise ValueError('Nonfinite exported threshold or leaf')
    if splits == 0:
        return
    visited_splits, visited_leaves = set(), set()

    def visit(index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError('Tree child indices must be integers')
        if index < 0:
            leaf = ~index
            if not 0 <= leaf < leaves or leaf in visited_leaves:
                raise ValueError('Invalid or multiply referenced tree leaf')
            visited_leaves.add(leaf)
            return
        if index >= splits or index in visited_splits:
            raise ValueError('Tree contains a cycle, shared child or invalid split index')
        visited_splits.add(index)
        visit(tree['left'][index])
        visit(tree['right'][index])

    visit(0)
    if len(visited_splits) != splits or len(visited_leaves) != leaves:
        raise ValueError('Tree contains unreachable nodes')


def validate_ranking_audit(audit, baseline_rows):
    fields = {'training_rows', 'group_count', 'min_group_size', 'max_group_size',
              'dropped_groups', 'dropped_rows', 'tied_groups', 'relevance_counts',
              'relevance_levels', 'minimum_group_size'}
    if not isinstance(audit, dict) or set(audit) != fields:
        raise ValueError('Expected only fixed ranking-group aggregate evidence')
    if audit['relevance_levels'] != 7 or audit['minimum_group_size'] != 30:
        raise ValueError('Ranking requires seven relevance levels and a 30-name minimum')
    positive = ('training_rows', 'group_count', 'min_group_size', 'max_group_size')
    nonnegative = ('dropped_groups', 'dropped_rows', 'tied_groups')
    if (not all(positive_integer(audit[key]) for key in positive)
            or not all(isinstance(audit[key], int) and not isinstance(audit[key], bool)
                       and audit[key] >= 0 for key in nonnegative)):
        raise ValueError('Invalid ranking-group counts')
    rows, groups = audit['training_rows'], audit['group_count']
    smallest, largest = audit['min_group_size'], audit['max_group_size']
    if (not 30 <= smallest <= largest or not groups*smallest <= rows <= groups*largest
            or rows+audit['dropped_rows'] != baseline_rows or audit['tied_groups'] > groups):
        raise ValueError('Ranking-group dimensions differ from the mature baseline prefix')
    dropped_groups, dropped_rows = audit['dropped_groups'], audit['dropped_rows']
    if not dropped_groups <= dropped_rows <= 29*dropped_groups:
        raise ValueError('Dropped ranking groups must each contain fewer than 30 names')
    counts = audit['relevance_counts']
    if (not isinstance(counts, list) or len(counts) != 7
            or not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in counts)
            or sum(counts) != rows):
        raise ValueError('Seven relevance-bin counts must cover every retained ranking row')


def validate_models(model, features, expected_params, ranking=False):
    if not set(model).issubset(MODEL_FIELDS) or MODEL_FIELDS - {'feature_validity'} != set(model) - {'feature_validity'}:
        raise ValueError('Unexpected model export fields; only parameters and aggregate evidence are accepted')
    if model['status'] != 'complete':
        raise ValueError('All three seal models must finish before import')
    if model['features'] != features or model['num_boost_round'] != 120 or model['linear_ridge'] != 50.:
        raise ValueError('Feature order, tree count or linear regularization differs')
    if model['component_weights'] != {'lin': 1., 'gb': 1.} or model['params'] != expected_params:
        raise ValueError('Fixed model parameters differ')
    if len(model['seals']) != 3 or [entry['seal'] for entry in model['seals']] != list(SEALS):
        raise ValueError('Expected exactly the three ordered seal years')
    audits = []
    previous = None
    for entry, year in zip(model['seals'], SEALS):
        if set(entry) != (SEAL_FIELDS | ({'ranking_audit'} if ranking else set())):
            raise ValueError('Unexpected seal fields; raw training rows cannot be imported')
        cutoff, active = datetime(year, 1, 1), datetime(year, 2, 1)
        if timestamp(entry['cutoff']) != cutoff or timestamp(entry['available_from']) != active:
            raise ValueError('Seal cutoff or model activation differs from the registered clock')
        origin, endpoint, risk = [timestamp(entry[key]) for key in ('latest_origin', 'latest_endpoint', 'latest_risk_source')]
        if not datetime(2021, 1, 1) <= origin < endpoint < cutoff < active:
            raise ValueError('Training labels are not mature before the seal cutoff')
        if not datetime(2021, 1, 1) <= risk < origin.replace(hour=0, minute=0, second=0, microsecond=0):
            raise ValueError('Risk source is not dated before the feature origin')
        rows = entry['training_rows']
        counts = entry['slot_training_rows']
        if (not positive_integer(rows) or not isinstance(counts, list) or len(counts) != 16
                or not all(positive_integer(value) for value in counts) or sum(counts) != rows):
            raise ValueError('Expected positive training rows and consistent 16-slot counts')
        if previous and (rows <= previous['training_rows'] or endpoint <= timestamp(previous['latest_endpoint'])):
            raise ValueError('Seal prefixes must expand with mature history')
        if ranking:
            validate_ranking_audit(entry['ranking_audit'], rows)
        if set(entry['linear']) != set(features):
            raise ValueError('Linear model feature keys differ')
        for values in entry['linear'].values():
            if not isinstance(values, list) or len(values) != 16 or not all(finite_number(value) for value in values):
                raise ValueError('Expected 16 finite weights for every linear feature')
        if not isinstance(entry['trees'], list) or len(entry['trees']) != 120:
            raise ValueError('Expected exactly 120 exported trees per seal')
        for tree in entry['trees']:
            verify_tree(tree, len(features), max_leaves=expected_params['num_leaves'])
        error = entry['tree_export_max_absolute_difference']
        if not finite_number(error) or not 0 <= error < 1e-8:
            raise ValueError('Tree inference export error must be below 1e-8')
        audit = {key: entry[key] for key in SEAL_FIELDS - {'linear', 'trees'}}
        audit['tree_count'] = len(entry['trees'])
        audit['feature_count'] = len(features)
        if ranking:
            audit['ranking_audit'] = entry['ranking_audit']
        audits.append(audit)
        previous = entry
    return audits


def verify_sources(plan, folder, trainer_name, root=None):
    root = ROOT if root is None else Path(root)
    trainer = folder / trainer_name
    if sha256(trainer) != plan['script_sha256'] or sha256(root / 'scripts' / trainer_name) != plan['script_sha256']:
        raise ValueError('Trainer source differs from the frozen plan or current local source')
    dependencies = plan.get('sources', {}).values() if 'sources' in plan else [plan['baseline_trainer']]
    for item in dependencies:
        target = folder / Path(item['path']).name
        if sha256(target) != item['sha256']:
            raise ValueError('A frozen training dependency differs from the plan')


def validate_causal_provenance(provenance, plan, plan_hash, features, fragment=False):
    if not set(provenance).issubset(BASE_PROVENANCE):
        raise ValueError('Unexpected causal provenance fields')
    expected = dict(plan_sha256=plan_hash, script_sha256=plan['script_sha256'], sources=plan['sources'],
        features=features, target='next market day same exact slot close*adjust_factor',
        label_endpoint_condition='origin < seal_Jan1 and endpoint < seal_Jan1',
        activation='seal_year_February_1', exposure_table='cpt_gifp_2026_exposure',
        exposure_lag_market_days=2, original_v2_exposure_lag_market_days=1,
        missing_risk_policy='drop rows lacking dated complete risk controls',
        target_standardization='original target float32 boundary; both residual normalization passes clipped at 3',
        feature_list_selection=('frozen original73 plus predefined frag_l5; no data-availability selection'
                                if fragment else 'frozen original73 a priori; no data-availability selection'),
        early_dates='no model before first 2024-02-01; caller supplies frozen causal fallback')
    if fragment:
        expected['feature_formula'] = FEATURE_FORMULA
    if provenance != expected:
        raise ValueError('Causal training provenance differs from the registered construction')


def validate_feature_validity(values):
    if not isinstance(values, list) or len(values) != 60:
        raise ValueError('Expected 60 monthly fragmentation availability aggregates')
    expected_months = [str(year) + f'{month:02d}' for year in range(2021, 2026) for month in range(1, 13)]
    for item, month in zip(values, expected_months):
        fields = {'feature', 'present_rows', 'finite_rows', 'finite_rate', 'month',
                  'training_rows', 'training_feature_finite_rows'}
        if set(item) != fields or item['month'] != month or item['feature'] != 'frag_l5':
            raise ValueError('Unexpected monthly feature audit schema')
        present, valid, trained, valid_trained = [item[key] for key in
            ('present_rows', 'finite_rows', 'training_rows', 'training_feature_finite_rows')]
        if (not positive_integer(present) or not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                                                   for value in (valid, trained, valid_trained))
                or valid > present or valid_trained > trained or trained > present):
            raise ValueError('Invalid fragmentation availability counts')
        if not finite_number(item['finite_rate']) or abs(item['finite_rate'] - valid / present) > 1e-12:
            raise ValueError('Fragmentation availability rate differs from counts')


def validate_huber_provenance(model, plan, plan_hash, baseline, baseline_hash, ranking=False):
    provenance = model['provenance']
    if set(provenance) != (RANK_PROVENANCE if ranking else HUBER_PROVENANCE):
        raise ValueError('Unexpected model-variant provenance fields')
    if (provenance['plan_sha256'] != plan_hash or provenance['script_sha256'] != plan['script_sha256']
            or provenance['baseline_model_sha256'] != baseline_hash
            or plan['baseline_model']['sha256'] != baseline_hash
            or provenance['baseline_trainer_sha256'] != plan['baseline_trainer']['sha256']
            or provenance['causal_training'] != baseline['provenance']):
        raise ValueError('DART baseline lineage differs from the registered complete causal model')
    if baseline['provenance']['script_sha256'] != plan['baseline_trainer']['sha256']:
        raise ValueError('DART baseline trainer differs from its causal training source')
    algorithm = {'objective': 'rank_xendcg'} if ranking else {'boosting_type':'dart','drop_seed':7,'drop_rate':.1,'skip_drop':.5,'max_drop':50,'uniform_drop':False}
    if provenance['algorithm_change'] != algorithm:
        raise ValueError('Expected the single fixed registered model algorithm change')
    reference = ('https://lightgbm.readthedocs.io/en/stable/Parameters.html#objective' if ranking else
                 'https://lightgbm.readthedocs.io/en/stable/Parameters.html#boosting')
    if (provenance['linear_component'] != 'copied unchanged from causal baseline'
            or provenance['parameter_reference'] != reference):
        raise ValueError('Unexpected DART parameter or linear-component declaration')
    if ranking:
        design = {key: provenance[key] for key in RANK_PROVENANCE-HUBER_PROVENANCE}
        if design != dict(group_reference='https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Dataset.html',
                ranking_label='floor(7*(average_rank(y)-0.5)/group_size), clipped to 0..6',
                relevance_levels=7, group_key='feature origin timestamp', minimum_group_size=30):
            raise ValueError('Ranking labels or grouping differ from the fixed seven-level design')
    cache_hashes = provenance['cache_sha256']
    if (set(cache_hashes) != {'x', 'y', 'origins', 'endpoints', 'risk_dates'}
            or cache_hashes != plan['cache_sha256']
            or not all(re.fullmatch('[0-9a-f]{64}', value) for value in cache_hashes.values())):
        raise ValueError('DART cache fingerprints differ from the registered fixed training arrays')
    manifest_hash = hashlib.sha256((json.dumps(baseline['provenance'], indent=2, ensure_ascii=False) + '\n').encode()).hexdigest()
    if (provenance['cache_manifest_sha256'] != manifest_hash
            or plan.get('cache_manifest_sha256', manifest_hash) != manifest_hash):
        raise ValueError('DART training-cache manifest differs from the original causal provenance')
    if [entry['seal'] for entry in model['seals']] != [entry['seal'] for entry in baseline['seals']]:
        raise ValueError('DART seal years differ from the baseline')
    for entry, parent in zip(model['seals'], baseline['seals']):
        common = SEAL_FIELDS - {'trees', 'tree_export_max_absolute_difference'}
        if any(entry[key] != parent[key] for key in common):
            raise ValueError('DART altered copied linear weights or mature training-sample evidence')


def import_parameters(model_path, plan_path=None, baseline_path=None, feature_manifest=None, trainer_name=None):
    model_path = Path(model_path)
    model = json.loads(model_path.read_text(encoding='utf-8'))
    params=model.get('params',{})
    if (params.get('boosting_type') != 'dart' or params.get('uniform_drop') is not False
            or type(params.get('drop_seed')) is not int or params['drop_seed'] != 7
            or type(params.get('max_drop')) is not int or params['max_drop'] != 50
            or params.get('objective') != 'regression'
            or 'causal_training' not in model.get('provenance',{})):
        raise ValueError('Import only the fixed DART regression branch')
    if plan_path is None:
        matches = [path for path in (ROOT / 'configs').glob('*.json')
                   if json.loads(path.read_text(encoding='utf-8')).get('plan_id') == model['plan_id']]
        if len(matches) != 1:
            raise ValueError('Expected one local frozen training plan')
        plan_path = matches[0]
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['plan_id'] != model['plan_id']:
        raise ValueError('Model and local training plan identities differ')
    if plan['plan_id'] == 'zr-v2-sealed-fit-20261025-cb':
        raise ValueError('This training plan was superseded by the corrected clipped-target construction')
    folder = ROOT / 'experiments' / plan['plan_id'] / 'source'
    if trainer_name is None:
        options = [path.name for path in folder.glob('train_*.py') if sha256(path) == plan['script_sha256']]
        if len(options) != 1:
            raise ValueError('Cannot identify the exact frozen trainer source')
        trainer_name = options[0]
    verify_sources(plan, folder, trainer_name)
    plan_hash = sha256(plan_path)
    frozen_plan = folder / plan_path.name
    if not frozen_plan.is_file() or sha256(frozen_plan) != plan_hash:
        raise ValueError('Local plan differs from the frozen source snapshot')
    original = original_feature_names(ROOT / 'team_factors/zr_v2_linear_gbdt/factor.ipynb')
    features = original
    is_variant = 'causal_training' in model['provenance']
    is_rank = model['params'].get('objective') == 'rank_xendcg'
    is_fragment = 'baseline_trainer' in plan.get('sources', {})
    if is_fragment:
        if feature_manifest is None:
            raise ValueError('The 74-feature extension requires an explicit feature manifest')
        manifest = json.loads(Path(feature_manifest).read_text(encoding='utf-8'))
        features = original + ['frag_l5']
        if manifest != dict(plan_id=plan['plan_id'], features=features, feature_formula=FEATURE_FORMULA):
            raise ValueError('Explicit feature extension manifest differs')
    expected_params = dict(BASE_PARAMS, num_threads=int(plan.get('num_threads', 4)))
    provenance = model['provenance']
    if is_variant:
        if baseline_path is None:
            raise ValueError('DART import requires explicitly registered baseline parameters')
        baseline_path = Path(baseline_path)
        baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
        evidence_path = ROOT / 'experiments' / baseline['plan_id'] / 'training.json'
        baseline_evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
        baseline_hash = sha256(baseline_path)
        if (baseline['status'] != 'complete' or baseline_evidence['status'] != 'complete'
                or baseline_evidence['model_sha256'] != baseline_hash
                or baseline_evidence['plan_sha256'] != baseline['provenance']['plan_sha256']
                or baseline['features'] != original):
            raise ValueError('DART baseline must have an independently accepted 73-feature parameter import')
        baseline_plans = [path for path in (ROOT / 'configs').glob('*.json')
                          if json.loads(path.read_text(encoding='utf-8')).get('plan_id') == baseline['plan_id']]
        if len(baseline_plans) != 1:
            raise ValueError('Expected one registered DART baseline plan')
        baseline_plan_path = baseline_plans[0]
        baseline_plan = json.loads(baseline_plan_path.read_text(encoding='utf-8'))
        baseline_folder = ROOT / 'experiments' / baseline['plan_id'] / 'source'
        if (sha256(baseline_plan_path) != baseline_evidence['plan_sha256']
                or sha256(baseline_folder / baseline_plan_path.name) != baseline_evidence['plan_sha256']):
            raise ValueError('Accepted DART baseline plan differs from its frozen source')
        verify_sources(baseline_plan, baseline_folder, Path(plan['baseline_trainer']['path']).name)
        validate_causal_provenance(baseline['provenance'], baseline_plan,
                                  baseline_evidence['plan_sha256'], original)
        validate_models(baseline, original, dict(BASE_PARAMS,
                        num_threads=int(baseline_plan.get('num_threads', 4))))
        validate_huber_provenance(model, plan, plan_hash, baseline, baseline_hash, ranking=is_rank)
        expected_params.update({'objective':'rank_xendcg'} if is_rank else {'boosting_type':'dart','drop_seed':7,'drop_rate':.1,'skip_drop':.5,'max_drop':50,'uniform_drop':False})
    else:
        if plan.get('start') != '2021-01-01' or plan.get('end') != '2025-12-31':
            raise ValueError('Training construction range differs')
        if plan['datasources'].get('exposure') != 'cpt_gifp_2026_exposure':
            raise ValueError('Expected the authorized risk mapping')
        validate_causal_provenance(provenance, plan, plan_hash, features, fragment=is_fragment)
    audits = validate_models(model, features, expected_params, ranking=is_rank)
    if is_fragment:
        validate_feature_validity(model.get('feature_validity'))
    elif 'feature_validity' in model:
        raise ValueError('Baseline export unexpectedly contains extension audit fields')
    summary = dict(plan_id=plan['plan_id'], status='complete', model_sha256=sha256(model_path),
        plan_sha256=plan_hash, importer_sha256=sha256(__file__), features=features, feature_count=len(features),
        params=model['params'], num_boost_round=120, linear_ridge=50., component_weights=model['component_weights'],
        provenance=provenance, seals=audits,
        risk_validation='Frozen trainer enforces the two-market-day mapping and rowwise source<origin; importer independently checks aggregate date bounds.',
        data_boundary='Learned coefficients, tree structures and aggregate training evidence.')
    if is_fragment:
        summary['feature_manifest_sha256'] = sha256(feature_manifest)
        summary['feature_validity'] = model['feature_validity']
    target = ROOT / 'experiments' / plan['plan_id']
    target.mkdir(parents=True, exist_ok=True)
    parameters = target / 'parameters.json'
    if parameters.exists() and parameters.read_bytes() != model_path.read_bytes():
        raise ValueError('Existing frozen parameter export differs; allocate a new experiment')
    if not parameters.exists():
        parameters.write_bytes(model_path.read_bytes())
    summary_path = target / 'training.json'
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding='utf-8'))
        if previous['model_sha256'] != summary['model_sha256'] or previous['plan_sha256'] != summary['plan_sha256']:
            raise ValueError('Existing training summary belongs to different parameters or plan')
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'plan_id': plan['plan_id'], 'parameters': str(parameters),
                      'model_sha256': summary['model_sha256'], 'feature_count': len(features), 'seals': list(SEALS)}))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--plan')
    parser.add_argument('--baseline-parameters')
    parser.add_argument('--feature-manifest')
    parser.add_argument('--trainer-name')
    args = parser.parse_args()
    import_parameters(args.model, args.plan, args.baseline_parameters, args.feature_manifest, args.trainer_name)
