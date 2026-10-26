"""Build the fixed M052 neural correlation-objective successor."""

import argparse
import json
from pathlib import Path

from build_round3_candidates import write_notebook
from build_zr_neural import replace_neural_source
from build_zr_full135 import ROOT,PARENT_SHA,notebook_code,sha
from import_zr_neural_ic import import_parameters


def build(parameters_path,plan_path):
    parameters_path,plan_path=Path(parameters_path),Path(plan_path)
    accepted=import_parameters(parameters_path,plan_path)
    if accepted['status']!='complete':return accepted
    parent=ROOT/'notebooks/candidates/M036/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen feature parent differs')
    source,_=notebook_code(parent)
    model=json.loads(parameters_path.read_text(encoding='utf-8'))
    changed=replace_neural_source(source,model)
    metadata=dict(kind='dated_neural_correlation_model',parent_notebook_sha256=PARENT_SHA,
        training_plan_id=model['plan_id'],model_parameters_sha256=sha(parameters_path),
        training_provenance=model['provenance'],architecture=model['seals'][0]['architecture'],
        objective=model['params']['objective'],reference_model='M008',reference_weight=1.,neural_weight=1.,history_months=24,
        inference_precision='training storage; zscore float64 then float32; NumPy float64 forward')
    target=ROOT/'notebooks/candidates/M052/factor.ipynb'
    if target.exists():
        old,old_meta=notebook_code(target)
        if old!=changed or old_meta['model_parameters_sha256']!=sha(parameters_path):
            raise ValueError('Frozen M052 differs; allocate a new experiment')
    else:write_notebook('M052','截面相关性目标神经网络',changed,metadata)
    return dict(status='ready',candidate='M052',path=str(target),notebook_sha256=sha(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();print(json.dumps(build(args.parameters,args.plan)))
