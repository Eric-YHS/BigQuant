"""Embed the completed M045 raw-market-state tree in the frozen ensemble."""

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from build_round3_candidates import write_notebook
from build_zr_refit_candidates import code, function, sha
from import_zr_refit_parameters import validate_models


ROOT = Path(__file__).resolve().parents[1]
STATE_FIELDS = ['market_breadth_raw','market_return_raw']


def validate_market_model(path, expected_sha256, baseline_path, baseline_sha256, helper_sha256):
    if sha(path) != expected_sha256 or sha(baseline_path) != baseline_sha256:
        raise ValueError('Registered market-model or causal-baseline fingerprint differs')
    model = json.loads(Path(path).read_text(encoding='utf-8'))
    baseline = json.loads(Path(baseline_path).read_text(encoding='utf-8'))
    if baseline['status'] != 'complete' or len(baseline['features']) != 73 or baseline['params']['objective'] != 'regression':
        raise ValueError('Require the completed original73 causal L2 control')
    features = baseline['features']+STATE_FIELDS
    threads = model['params'].get('num_threads')
    if not isinstance(threads,int) or isinstance(threads,bool) or threads < 1:
        raise ValueError('Register a positive market-model CPU thread count')
    validate_models(model,features,dict(baseline['params'],num_threads=threads))
    provenance = model['provenance']
    if (provenance['baseline_model_sha256'] != baseline_sha256 or provenance['causal_training'] != baseline['provenance']
            or provenance['baseline_trainer_sha256'] != baseline['provenance']['script_sha256']
            or provenance['market_helper_sha256'] != helper_sha256):
        raise ValueError('Market-state training lineage differs from the registered causal control')
    if provenance['raw_state_features'] != STATE_FIELDS or provenance['state_normalization'] != 'raw float32; bypass stock cross-sectional zscore':
        raise ValueError('Market-state inputs must preserve their raw cross-sectional constants')
    if provenance['linear_component'] != 'original73 copied exactly; both raw state coefficients fixed zero':
        raise ValueError('Market-state training must preserve the causal linear component')
    causal = provenance['causal_training']
    if (causal['activation'] != 'seal_year_February_1' or causal['exposure_lag_market_days'] != 2
            or causal['label_endpoint_condition'] != 'origin < seal_Jan1 and endpoint < seal_Jan1'):
        raise ValueError('Market model lacks mature-prefix provenance')
    if len(provenance['state_month_quality']) != 60:
        raise ValueError('Complete the full original five-year market-state extraction')
    for fitted,parent in zip(model['seals'],baseline['seals']):
        if any(fitted[key] != value for key,value in parent.items() if key not in ['linear','trees','tree_export_max_absolute_difference']):
            raise ValueError('Market-model training prefix differs from the causal baseline')
        if any(fitted['linear'][name] != parent['linear'][name] for name in baseline['features']):
            raise ValueError('Market-model original73 linear coefficients changed')
        if any(fitted['linear'][name] != [0.]*16 for name in STATE_FIELDS):
            raise ValueError('Raw state linear coefficients must remain zero')
    return model,baseline


def inject_market_components(parent_source):
    tree = function(parent_source,'refit_components_main')
    old = '        refit_Z = {name: np.nan_to_num(zscore(refit_B[name])) for name in refit_feature_names}'
    if tree.count(old) != 1:
        raise ValueError('Review the immutable refit feature-normalization boundary')
    new = '''        refit_market_states = fetch_market_states(datasources, t0, t1)
        refit_raw_states = align_market_states(refit_market_states, pd.DatetimeIndex(P.slots))
        refit_Z = {name: np.repeat(refit_raw_states[:, STATE_FIELDS.index(name), None], P.N, axis=1)
                   if name in STATE_FIELDS else np.nan_to_num(zscore(refit_B[name]))
                   for name in refit_feature_names}'''
    tree = tree.replace(old,new,1)
    ast.parse(tree)
    return tree


def build(parameters, parameters_sha256, baseline_parameters, baseline_sha256, identity='M045', parent=None):
    parent = Path(parent or ROOT/'notebooks/candidates/M041/factor.ipynb')
    parent_source = code(parent)
    parent_notebook = json.loads(parent.read_text(encoding='utf-8'))
    parent_metadata = parent_notebook['metadata']['gifp']
    if parent_metadata['algorithm'] != 'l2' or parent_metadata['refit_parameters_sha256'] != baseline_sha256:
        raise ValueError('Use the frozen M041 parent built from the exact causal baseline parameters')
    helper_path = ROOT/'src/gifp_factor/zr_market_state.py'
    model,baseline = validate_market_model(parameters,parameters_sha256,baseline_parameters,baseline_sha256,sha(helper_path))
    text = ast.parse(parent_source)
    payload_nodes = [node for node in text.body if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='REFIT_PAYLOAD' for target in node.targets)]
    if len(payload_nodes) != 1:
        raise ValueError('Expected one immutable parent refit payload')
    payload = dict(features=model['features'],seals=[{key:value for key,value in record.items()
                   if key in ['seal','linear','trees']} for record in model['seals']])
    encoded = base64.b64encode(zlib.compress(json.dumps(payload,separators=(',',':')).encode(),9)).decode()
    old_assignment = ast.get_source_segment(parent_source,payload_nodes[0])
    new_assignment = 'REFIT_PAYLOAD = '+repr(encoded)
    source = parent_source.replace(old_assignment,new_assignment,1)
    old_component = function(source,'refit_components_main')
    source = source.replace(old_component,inject_market_components(source),1)
    helper = helper_path.read_text(encoding='utf-8')
    embedded_helper = '\n\n'.join(ast.get_source_segment(helper,node) for node in ast.parse(helper).body
        if isinstance(node,(ast.Import,ast.Assign,ast.FunctionDef)))
    boundary = '\n\n'+new_assignment
    if source.count(boundary) != 1:
        raise ValueError('Review the market-state helper insertion boundary')
    source = source.replace(boundary,'\n\n'+embedded_helper+boundary,1)
    ast.parse(source)
    write_notebook(identity,'保留原始市场状态的条件树模型',source,dict(
        kind='causal_v2_raw_market_state_ensemble',algorithm='l2_raw_market_state',
        parent_experiment='M041',parent_notebook_sha256=sha(parent),
        baseline_parameters_sha256=baseline_sha256,refit_parameters_sha256=parameters_sha256,
        market_helper_sha256=sha(helper_path),raw_state_features=STATE_FIELDS,
        state_normalization='raw float32; bypass stock cross-sectional zscore',
        original73_linear='preserved exactly',raw_state_linear='zero',
        child_weights={'full_v3':1.,'M008':1.,'refit_v2':1.5},
        training_provenance=model['provenance'],refit_feature_count=75,
        parameter_availability='seal_year_February_1',early_dates='cross_section_normalized_M008_fallback',
        full_first_day=True,end_date_convention='date_only_includes_complete_day_datetime_exact'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parameters',required=True)
    parser.add_argument('--parameters-sha256',required=True)
    parser.add_argument('--baseline-parameters',required=True)
    parser.add_argument('--baseline-sha256',required=True)
    parser.add_argument('--identity',default='M045')
    parser.add_argument('--parent')
    args = parser.parse_args()
    build(args.parameters,args.parameters_sha256,args.baseline_parameters,args.baseline_sha256,args.identity,args.parent)
