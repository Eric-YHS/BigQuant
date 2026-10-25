"""Fit the fixed 73-feature model plus one recent-trade fragmentation feature.

Run in the authorized GIFP space with the same registered market/risk mappings
and matured-label construction as train_zr_v2_sealed.py. The original trainer
is a hashed dependency, never rewritten. Raw caches remain in that space.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

FEATURE_NAME = 'frag_l5'
REQUIRED_FIELDS = ('dn_l5','a_l5','dn','a')


def fragmentation_feature(dn_l5,a_l5,dn,a):
    """Log recent trades-per-currency relative to the full 15-minute window."""
    values = np.broadcast_arrays(*[np.asarray(value,dtype=np.float64)
                                  for value in (dn_l5,a_l5,dn,a)])
    valid = np.logical_and.reduce([np.isfinite(value) & (value > 0) for value in values])
    result = np.full(values[0].shape,np.nan,dtype=np.float64)
    # Avoid forming dn_l5*a/(a_l5*dn): products can overflow for valid inputs.
    with np.errstate(all='ignore'):
        result[valid] = (np.log(values[0][valid])-np.log(values[1][valid])
                         -np.log(values[2][valid])+np.log(values[3][valid]))
    result[~np.isfinite(result)] = np.nan
    return result.astype(np.float32)


def fragment_feature_factory(panel,original_factory):
    """Shared training/inference factory; preserve all original feature arrays."""
    features = original_factory(panel)
    if FEATURE_NAME in features:
        raise ValueError('Fragment feature name collides with original factory')
    missing = [name for name in REQUIRED_FIELDS if name not in panel.S.columns]
    if missing:
        raise ValueError('Missing strict slot fields: '+','.join(missing))
    features[FEATURE_NAME] = fragmentation_feature(*[panel.mat(name,np.float64) for name in REQUIRED_FIELDS])
    return features


def fixed_fragment_names(original_names):
    names = list(original_names)
    if len(names) != 73 or len(set(names)) != 73 or FEATURE_NAME in names:
        raise ValueError('Expected the original distinct 73 feature names')
    return names+[FEATURE_NAME]


def fragmentation_availability(feature,present,target_rows):
    target_mask = present[np.asarray(target_rows,dtype=int)]
    finite = np.isfinite(feature[np.asarray(target_rows,dtype=int)])
    count = int(target_mask.sum())
    valid = int((finite & target_mask).sum())
    return dict(feature=FEATURE_NAME,present_rows=count,finite_rows=valid,
                finite_rate=(valid/count if count else None))


def _replace_once(source,old,new):
    if source.count(old) != 1:
        raise ValueError('Review frozen trainer extension at: '+old[:100])
    return source.replace(old,new,1)


def fragment_run_source(baseline_source):
    """Derive only the new run; all causal/model helpers stay baseline functions."""
    node = next(n for n in ast.parse(baseline_source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    source = ast.get_source_segment(baseline_source,node)
    source = _replace_once(source,"    names = fixed_feature_names(plan['sources']['v2']['path'])",
        "    names = fixed_fragment_names(fixed_feature_names(plan['sources']['v2']['path']))\n    feature_count = len(names)")
    source = _replace_once(source,'    cache = Path(plan[\'cache_directory\'])',
        '''    cache = Path(plan['cache_directory'])
    if 'fragment' not in cache.name.lower():
        raise ValueError('Use an independent fragment-named cache directory')''')
    source = _replace_once(source,"feature_list_selection='frozen original73 a priori; no data-availability selection',",
        "feature_list_selection='frozen original73 plus predefined frag_l5; no data-availability selection',\n        feature_formula='log(dn_l5)-log(a_l5)-log(dn)+log(a); positive finite inputs',")
    source = _replace_once(source,"completed_months=[], seals=[])",
                           "completed_months=[], feature_validity=[], seals=[])")
    source = _replace_once(source,'                features = factory.base_series(panel)',
                           '                features = fragment_feature_factory(panel, factory.base_series)')
    source = _replace_once(source,'                x = np.empty((len(tt), 74), dtype=np.float32)',
        '''                validity = fragmentation_availability(features[FEATURE_NAME],present,target_rows)
                validity.update(month=key, training_rows=int(len(tt)),
                    training_feature_finite_rows=int(np.isfinite(features[FEATURE_NAME][rr,nn]).sum()))
                save(cache/(key+'.feature_summary.json'),validity)
                x = np.empty((len(tt), feature_count+1), dtype=np.float32)''')
    source = _replace_once(source,'                x[:, 73] = rr % 16',
                           '                x[:, feature_count] = rr % 16')
    source = _replace_once(source,'            chunks.append(chunk)',
        '''            validity_path = cache/(key+'.feature_summary.json')
            if not validity_path.exists():
                raise ValueError('Fragment cache lacks its monthly availability summary')
            state['feature_validity'].append(json.loads(validity_path.read_text(encoding='utf-8')))
            chunks.append(chunk)''')
    source = _replace_once(source,"shape=(total, 74)","shape=(total, feature_count+1)")
    source = _replace_once(source,"linear_ridge=50., component_weights={'lin': 1., 'gb': 1.})",
        "linear_ridge=50., component_weights={'lin': 1., 'gb': 1.},\n                      feature_validity=state['feature_validity'])")
    source = _replace_once(source,"pooled_linear(x, arrays['y'], x[:, 73], mask, 73)",
                           "pooled_linear(x, arrays['y'], x[:, feature_count], mask, feature_count)")
    ast.parse(source)
    return source


def run(plan_path,query=None):
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    item = plan['sources']['baseline_trainer']
    path = Path(item['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise ValueError('Frozen baseline trainer fingerprint mismatch')
    loader = importlib.util.spec_from_file_location('frozen_zr_v2_trainer',path)
    baseline = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(baseline)
    namespace = dict(vars(baseline))
    # The new run's source fingerprint is this script, while baseline helpers
    # remain their original unchanged functions and global environment.
    namespace.update(__file__=__file__,fragment_feature_factory=fragment_feature_factory,
                     fixed_fragment_names=fixed_fragment_names,FEATURE_NAME=FEATURE_NAME,
                     fragmentation_availability=fragmentation_availability)
    source = fragment_run_source(path.read_text(encoding='utf-8'))
    exec(compile(source,'registered_fragment_run','exec'),namespace)
    return namespace['run'](plan_path,query=query)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plan')
    run(parser.parse_args().plan)
