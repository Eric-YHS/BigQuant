"""Fit one fixed cross-sectional rank_xendcg variant from the causal v2 training cache inside GIFP.

Required plan: plan_id, script_sha256, baseline_model {path,sha256},
baseline_trainer {path,sha256}, cache_directory, cache_sha256 (x/y/origins/
endpoints/risk_dates filename stems -> SHA256), output, optional num_threads.
The cache and all individual rows remain in the authorized GIFP workspace.
The linear component is copied from the causal v2 baseline without change.
"""

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ALGORITHM = dict(objective='rank_xendcg')
RANK_LEVELS = 7
MIN_GROUP_SIZE = 30
REFERENCE = 'https://lightgbm.readthedocs.io/en/stable/Parameters.html#objective'
GROUP_REFERENCE = 'https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Dataset.html'
CACHE_ARRAYS = ['x', 'y', 'origins', 'endpoints', 'risk_dates']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def describe_cache(directory):
    directory = Path(directory)
    return dict(cache_sha256={name: sha(directory/(name+'.npy')) for name in CACHE_ARRAYS},
                cache_shapes={name: list(np.load(directory/(name+'.npy'), mmap_mode='r').shape)
                              for name in CACHE_ARRAYS},
                cache_manifest_sha256=sha(directory/'training_cache_manifest.json'))


def grouped_relevance(origins,targets,mask,levels=RANK_LEVELS,min_group_size=MIN_GROUP_SIZE):
    """Build contiguous per-origin ranking groups using matured rows only.

    Average ties receive the same relevance; without ties the seven bins have
    nearly equal size. A wholly tied group receives the middle level (3).
    Groups below the fixed 30-name baseline target floor are excluded and counted.
    """
    if levels != 7 or min_group_size != 30:
        raise ValueError('The fixed ranking design uses seven levels and 30-name minimum')
    origins = pd.DatetimeIndex(origins).as_unit('ns')
    targets = np.asarray(targets,dtype=float)
    mask = np.asarray(mask,dtype=bool)
    if targets.shape != mask.shape or targets.shape != (len(origins),):
        raise ValueError('Ranking origins, targets, and maturity mask must align')
    indices = np.flatnonzero(mask)
    selected_origins = origins[indices]
    if selected_origins.hasnans or not selected_origins.is_monotonic_increasing:
        raise ValueError('Ranking rows must be ordered in contiguous origin groups')
    if not len(indices) or not np.isfinite(targets[indices]).all():
        raise ValueError('Ranking labels must be nonempty and finite within the mature prefix')
    bounds = np.r_[0,np.flatnonzero(selected_origins[1:] != selected_origins[:-1])+1,len(indices)]
    kept,labels,sizes = [],[],[]
    dropped_rows,dropped_groups,tied_groups = 0,0,0
    for start,end in zip(bounds[:-1],bounds[1:]):
        size = int(end-start)
        if size < min_group_size:
            dropped_rows += size
            dropped_groups += 1
            continue
        group_y = targets[indices[start:end]]
        ranks = pd.Series(group_y).rank(method='average').to_numpy()
        level = np.floor(levels*(ranks-.5)/size).clip(0,levels-1).astype(np.int32)
        kept.append(indices[start:end])
        labels.append(level)
        sizes.append(size)
        tied_groups += int(np.unique(group_y).size < size)
    if not kept:
        raise ValueError('No ranking groups remain after the fixed minimum-size rule')
    indices = np.concatenate(kept)
    relevance = np.concatenate(labels)
    group_sizes = np.asarray(sizes,dtype=np.int32)
    if int(group_sizes.sum()) != len(indices):
        raise ValueError('Ranking group sizes do not cover selected rows')
    audit = dict(training_rows=int(len(indices)),group_count=len(sizes),
                 min_group_size=int(group_sizes.min()),max_group_size=int(group_sizes.max()),
                 dropped_groups=dropped_groups,dropped_rows=dropped_rows,
                 tied_groups=tied_groups,relevance_counts=np.bincount(relevance,minlength=levels).tolist(),
                 relevance_levels=levels,minimum_group_size=min_group_size)
    return indices,relevance,group_sizes,audit


def run(plan_path):
    import lightgbm as lgb
    from threadpoolctl import threadpool_limits

    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    if sha(__file__) != plan['script_sha256']:
        raise ValueError('Register the current model-variant implementation')
    for name in ['baseline_model', 'baseline_trainer']:
        if sha(plan[name]['path']) != plan[name]['sha256']:
            raise ValueError('Registered causal baseline source changed')
    baseline = json.loads(Path(plan['baseline_model']['path']).read_text(encoding='utf-8'))
    if baseline['status'] != 'complete' or [item['seal'] for item in baseline['seals']] != [2024, 2025, 2026]:
        raise ValueError('Complete the three-seal causal baseline before the ranking comparison')
    if baseline['num_boost_round'] != 120 or len(baseline['features']) != 73:
        raise ValueError('Expected the fixed 73-feature, 120-tree v2 baseline')
    loader = importlib.util.spec_from_file_location('registered_causal_v2_trainer', plan['baseline_trainer']['path'])
    trainer = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(trainer)
    cache = Path(plan['cache_directory'])
    manifest = json.loads((cache/'training_cache_manifest.json').read_text(encoding='utf-8'))
    if manifest != baseline['provenance'] or manifest['script_sha256'] != plan['baseline_trainer']['sha256']:
        raise ValueError('Training cache does not belong to the causal baseline')
    description = describe_cache(cache)
    if set(plan['cache_sha256']) != set(CACHE_ARRAYS) or description['cache_sha256'] != plan['cache_sha256']:
        raise ValueError('Training arrays differ from the registered fixed cache')
    if plan.get('cache_manifest_sha256', description['cache_manifest_sha256']) != description['cache_manifest_sha256']:
        raise ValueError('Training cache manifest differs from the registered fixed cache')
    arrays = {name: np.load(cache/(name+'.npy'), mmap_mode='r') for name in CACHE_ARRAYS}
    rows = len(arrays['y'])
    if arrays['x'].shape != (rows, 74) or any(arrays[name].shape != (rows,) for name in CACHE_ARRAYS if name != 'x'):
        raise ValueError('Inconsistent fixed training-cache shapes')
    if baseline['provenance'].get('target_standardization') != 'original target float32 boundary; both residual normalization passes clipped at 3':
        raise ValueError('Use the corrected cd target cache for ranking')
    params = dict(baseline['params'], **ALGORITHM, num_threads=int(plan.get('num_threads', 4)))
    model_output = dict(plan_id=plan['plan_id'], status='training',
        provenance=dict(baseline_model_sha256=plan['baseline_model']['sha256'],
            baseline_trainer_sha256=plan['baseline_trainer']['sha256'], script_sha256=sha(__file__),
            plan_sha256=sha(plan_path), cache_sha256=description['cache_sha256'],
            cache_manifest_sha256=description['cache_manifest_sha256'],
            algorithm_change=ALGORITHM, linear_component='copied unchanged from causal baseline',
            parameter_reference=REFERENCE, group_reference=GROUP_REFERENCE, causal_training=baseline['provenance'],
            ranking_label='floor(7*(average_rank(y)-0.5)/group_size), clipped to 0..6',
            relevance_levels=RANK_LEVELS, group_key='feature origin timestamp', minimum_group_size=MIN_GROUP_SIZE),
        features=baseline['features'], num_boost_round=120, linear_ridge=baseline['linear_ridge'],
        component_weights=baseline['component_weights'], params=params, seals=[])
    state_file = Path(plan['output']).with_suffix('.state.json')
    state = dict(plan_id=plan['plan_id'], status='training', provenance=model_output['provenance'], completed_seals=[])
    save(state_file, state)
    with threadpool_limits(limits=1):
        for parent in baseline['seals']:
            cutoff = pd.Timestamp(year=parent['seal'], month=1, day=1)
            mask = trainer.prefix_mask(arrays['origins'], arrays['endpoints'], cutoff)
            if int(mask.sum()) != parent['training_rows'] or not mask.any():
                raise ValueError('Ranking training prefix differs from the baseline sample')
            if not (arrays['risk_dates'][mask] < arrays['origins'][mask].astype('datetime64[D]')).all():
                raise ValueError('Ranking prefix contains a noncausal risk exposure')
            indices, relevance, group_sizes, ranking_audit = grouped_relevance(
                arrays['origins'],arrays['y'],mask)
            training = lgb.Dataset(np.asarray(arrays['x'][indices]), relevance,
                                   group=group_sizes, free_raw_data=True)
            model = lgb.train(params, training, num_boost_round=120)
            trees = [trainer.flatten(tree['tree_structure']) for tree in model.dump_model()['tree_info']]
            selected = np.random.default_rng(7).choice(indices, min(512, len(indices)), replace=False)
            values = np.asarray(arrays['x'][selected], dtype=np.float64)
            error = float(np.max(np.abs(model.predict(values, raw_score=True)-trainer.predict_trees(values, trees))))
            if not np.isfinite(error) or error > 1e-8:
                raise ValueError('Ranking tree export does not reproduce LightGBM')
            record = {key: value for key, value in parent.items() if key not in ['trees', 'tree_export_max_absolute_difference']}
            record.update(trees=trees, tree_export_max_absolute_difference=error, ranking_audit=ranking_audit)
            model_output['seals'].append(record)
            save(plan['output'], model_output)
            state['completed_seals'].append({key: value for key, value in record.items() if key not in ['linear', 'trees']})
            save(state_file, state)
            print(json.dumps(dict(event='rank_seal_complete', seal=parent['seal'], training_rows=int(mask.sum()))), flush=True)
            del model, training
            gc.collect()
    model_output['status'] = state['status'] = 'complete'
    save(plan['output'], model_output)
    save(state_file, state)
    return model_output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plan_or_cache')
    parser.add_argument('--describe-cache', action='store_true')
    args = parser.parse_args()
    if args.describe_cache:
        print(json.dumps(describe_cache(args.plan_or_cache), indent=2))
    else:
        run(args.plan_or_cache)
