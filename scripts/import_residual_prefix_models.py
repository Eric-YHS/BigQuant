"""Verify aggregate residual-model parameters and keep their dated provenance."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np


def run(model_path,state_path):
    root=Path(__file__).resolve().parents[1]
    path=Path(model_path)
    model=json.loads(path.read_text(encoding='utf-8'))
    state=json.loads(Path(state_path).read_text(encoding='utf-8'))
    plans=[p for p in (root/'configs').glob('*.json') if json.loads(p.read_text(encoding='utf-8')).get('plan_id')==model['plan_id']]
    if len(plans)!=1 or hashlib.sha256(plans[0].read_bytes()).hexdigest()!=model['plan_sha256']:
        raise ValueError('Unmatched residual fitting plan')
    plan=json.loads(plans[0].read_text(encoding='utf-8'))
    if state['status']!='complete' or state['plan_sha256']!=model['plan_sha256']:
        raise ValueError('Residual training is incomplete')
    archive=root/'experiments'/model['plan_id']/'source'
    for name,key in [('train_residual_prefix_models.py','script_sha256'),('residual_training.py','helper_sha256')]:
        digest=hashlib.sha256((archive/name).read_bytes()).hexdigest()
        if digest!=model[key] or digest!=plan[key]:
            raise ValueError('Residual fitting source differs')
    original=json.loads((root/'parameters/slot_year/parameters.json').read_text(encoding='utf-8'))
    if model['features']!=original['features'] or model['ridge']!=50. or model['exposure_lag_market_days']!=2:
        raise ValueError('Residual model specification differs')
    notebook=root/'notebooks/candidates/M006/factor.ipynb'
    digest=hashlib.sha256(notebook.read_bytes()).hexdigest()
    if digest!=model['feature_notebook_sha256'] or digest!=plan['notebook_sha256']:
        raise ValueError('Residual feature source changed')
    if [item['cutoff'] for item in model['snapshots']]!=plan['cutoffs'] or len(state['completed_chunks'])!=10:
        raise ValueError('Residual fitting intervals are incomplete')
    records=[]
    for fitted,accumulated in zip(model['snapshots'],state['snapshots']):
        for key in ('cutoff','training_rows','slot_training_sections','latest_origin','latest_endpoint','latest_risk_source'):
            if fitted[key]!=accumulated[key]:
                raise ValueError('Residual fitting audit differs')
        risk,origin,endpoint,cutoff=[datetime.fromisoformat(fitted[key]) for key in ('latest_risk_source','latest_origin','latest_endpoint','cutoff')]
        if not risk<origin.replace(hour=0,minute=0,second=0,microsecond=0)<origin<endpoint<cutoff:
            raise ValueError('Residual training data are not fully mature')
        counts=np.asarray(fitted['slot_training_sections'])
        weights=np.asarray(fitted['weights'])
        if weights.shape!=(16,48) or counts.shape!=(16,) or (counts<20).any() or not np.isfinite(weights).all():
            raise ValueError('Malformed residual model coefficient arrays')
        if not 180*counts.sum()<=fitted['training_rows']<=300*counts.sum():
            raise ValueError('Residual training counts differ from the fixed coverage bounds')
        if fitted['training_days']!=len(accumulated['training_days']):
            raise ValueError('Residual training day count differs')
        np.testing.assert_allclose(weights,np.asarray(accumulated['sums'])/counts[:,None],rtol=0,atol=1e-12)
        records.append({key:value for key,value in fitted.items() if key!='weights'})
    target=root/'parameters/slot_residual/parameters.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.read_bytes()!=path.read_bytes():
        raise ValueError('Use a new parameter version')
    shutil.copyfile(path,target)
    record=dict(plan_id=model['plan_id'],plan_sha256=model['plan_sha256'],script_sha256=model['script_sha256'],
                helper_sha256=model['helper_sha256'],feature_notebook_sha256=digest,
                parameter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),status='complete',
                exposure_lag_market_days=2,snapshots=records,completed_at=state['completed_at'],
                process_peak_rss_mb=state['process_peak_rss_mb'],
                process_elapsed_seconds=datetime.fromisoformat(state['completed_at']).timestamp()-state['process_created'])
    (root/'experiments'/model['plan_id']/'training.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='complete',snapshots=len(records),parameter_sha256=record['parameter_sha256'])))


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
