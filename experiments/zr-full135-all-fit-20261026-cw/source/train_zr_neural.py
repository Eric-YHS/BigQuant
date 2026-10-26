"""Fit a fixed small neural return model in the authorized GIFP workspace."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np


PARAMS = dict(hidden=[64, 32], activation='tanh', dropout=.1, epochs=8,
              batch_size=8192, learning_rate=.001, weight_decay=.01, seed=7,
              optimizer='AdamW', objective='mean_squared_error', num_threads=2,
              history_months=24)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def fit_network(x, y, indices, helper, feature_count=135, params=None):
    import torch
    from threadpoolctl import threadpool_limits

    settings = dict(PARAMS if params is None else params)
    if settings['hidden'] != [64, 32] or settings['activation'] != 'tanh':
        raise ValueError('Register a separate architecture before changing the model')
    indices = np.asarray(indices)
    if indices.ndim != 1 or not len(indices) or indices.dtype.kind not in 'iu':
        raise ValueError('Expected nonempty explicit training row indices')
    if (indices < 0).any() or (indices >= len(x)).any() or len(np.unique(indices)) != len(indices):
        raise ValueError('Training indices contain duplicates or out-of-range rows')
    if len(y) != len(x) or x.shape[1] != feature_count+1:
        raise ValueError('Training labels or feature matrix do not align')
    torch.manual_seed(settings['seed'])
    torch.set_num_threads(settings['num_threads'])
    torch.use_deterministic_algorithms(True)
    network = torch.nn.Sequential(
        torch.nn.Linear(feature_count+16, 64), torch.nn.Tanh(), torch.nn.Dropout(settings['dropout']),
        torch.nn.Linear(64, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(network.parameters(), lr=settings['learning_rate'],
                                  weight_decay=settings['weight_decay'])
    generator = np.random.default_rng(settings['seed'])
    history = []
    with threadpool_limits(limits=settings['num_threads']):
        for epoch in range(settings['epochs']):
            started = time.perf_counter()
            order = generator.permutation(indices)
            network.train()
            total, observations = 0., 0
            for first in range(0, len(order), settings['batch_size']):
                batch = order[first:first+settings['batch_size']]
                inputs = helper.neural_inputs(x[batch], feature_count)
                target = np.asarray(y[batch], dtype=np.float32)
                if target.ndim != 1 or not np.isfinite(target).all():
                    raise ValueError('Neural training labels must be finite scalars')
                prediction = network(torch.from_numpy(inputs)).ravel()
                loss = torch.nn.functional.mse_loss(prediction, torch.from_numpy(target))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite neural training loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                total += loss.item()*len(batch)
                observations += len(batch)
            history.append(dict(epoch=epoch+1, rows=observations, training_mse=total/observations,
                                seconds=time.perf_counter()-started))
            print(json.dumps(dict(event='neural_epoch_complete', **history[-1])), flush=True)
        network.eval()
        weights = {}
        for number, layer in enumerate([network[0], network[3], network[5]], 1):
            weights['w'+str(number)] = layer.weight.detach().numpy().T.tolist()
            weights['b'+str(number)] = layer.bias.detach().numpy().tolist()
        result = dict(architecture=dict(features=feature_count, slots=16, hidden=[64, 32], activation='tanh'),
                      weights=weights)
        sample = indices[np.random.default_rng(settings['seed']).choice(len(indices), min(512, len(indices)), replace=False)]
        with torch.no_grad():
            reference = network(torch.from_numpy(helper.neural_inputs(x[sample], feature_count))).ravel().numpy()
        actual = helper.predict_neural(x[sample], result, feature_count)
        difference = float(np.max(np.abs(actual-reference)))
        if not np.isfinite(difference) or difference > 1e-5:
            raise ValueError('Portable neural export does not reproduce actual PyTorch predictions')
    result.update(epochs=history, export_max_absolute_difference=difference,
                  training_rows=len(indices), torch_version=torch.__version__)
    del network, optimizer
    gc.collect()
    return result


def run(plan_path):
    import pandas as pd
    import psutil
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if sha(__file__)!=plan['script_sha256'] or plan['params']!=PARAMS or plan['history_window']!='24months':
        raise ValueError('Register the fixed neural architecture and mature training window')
    for key in ('full_trainer','neural_helper'):
        if sha(plan[key]['path'])!=plan[key]['sha256']:
            raise ValueError('Registered neural training dependency differs')
    def load(path,name):
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
    trainer=load(plan['full_trainer']['path'],'neural_causal_cache_validator')
    helper=load(plan['neural_helper']['path'],'neural_portable_forward')
    manifest,arrays=trainer.verify_cache(plan)
    state_path=Path(plan['output']).with_suffix('.state.json')
    if state_path.exists():
        previous=json.loads(state_path.read_text(encoding='utf-8'))
        if previous['plan_sha256']!=sha(plan_path):raise ValueError('Neural training plan changed')
        if previous['status']=='complete':return
        if psutil.pid_exists(previous['pid']) and abs(psutil.Process(previous['pid']).create_time()-previous['process_created'])<.01:
            raise ValueError('Registered neural training is already alive')
        raise ValueError('Review the incomplete neural training evidence before replacing it')
    provenance=dict(plan_sha256=sha(plan_path),script_sha256=sha(__file__),
        cache_manifest_sha256=plan['cache_manifest_sha256'],cache_context=manifest['context'],
        cache_files=manifest['files'],row_key_sha256=manifest['row_key_sha256'],
        full_trainer=plan['full_trainer'],neural_helper=plan['neural_helper'],
        cache_plan=plan['cache_plan'],cache_builder=plan['cache_builder'],causal_trainer=plan['causal_trainer'],
        history_window='24months',activation='seal_year_February_1',
        inference_inputs='135 ordered float32 zscores and 16-slot one-hot; NumPy float64 forward')
    output=dict(plan_id=plan['plan_id'],status='training',features=manifest['context']['features'],
        params=PARAMS,provenance=provenance,seals=[])
    state=dict(plan_id=plan['plan_id'],plan_sha256=sha(plan_path),status='training',pid=os.getpid(),
        process_created=psutil.Process().create_time(),provenance=provenance,seals=[])
    save(state_path,state)
    try:
        for year in [2024,2025,2026]:
            selected,start,cutoff=trainer.mature_window(arrays['origins'],arrays['endpoints'],arrays['risk_dates'],year,'24months')
            state.update(current_seal=year);save(state_path,state)
            indices=np.flatnonzero(selected)
            model=fit_network(arrays['x'],arrays['y'],indices,helper)
            model.update(seal=year,cutoff=str(cutoff),window_start=str(start),available_from=f'{year}-02-01 00:00:00',
                earliest_origin=str(pd.Timestamp(arrays['origins'][selected].min())),
                latest_origin=str(pd.Timestamp(arrays['origins'][selected].max())),
                latest_endpoint=str(pd.Timestamp(arrays['endpoints'][selected].max())),
                latest_risk_source=str(pd.Timestamp(arrays['risk_dates'][selected].max())))
            output['seals'].append(model);save(plan['output'],output)
            state['seals'].append({k:v for k,v in model.items() if k!='weights'});save(state_path,state)
        output['status']=state['status']='complete'
        save(plan['output'],output);save(state_path,state)
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));save(state_path,state)
        raise
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
