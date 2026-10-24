"""Keep M008 intact and substitute independently fitted dated risk-residual weights."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from build_round3_candidates import write_notebook


def build(model_path,identity='M009',pressure_window=45):
    root=Path(__file__).resolve().parents[1]
    if not re.fullmatch(r'M\d{3}',identity) or identity in ('M007','M008'):
        raise ValueError('Use a new model experiment identifier')
    path=Path(model_path)
    model=json.loads(path.read_text(encoding='utf-8'))
    parent=root/'notebooks/candidates/M008/factor.ipynb'
    digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    if digest!='82adccfc4b051af6107dcb437a91f4782cb68d7727c74008c40b7bc7f516a34c':
        raise ValueError('The frozen M008 source changed')
    notebook=json.loads(parent.read_text(encoding='utf-8'))
    source=''.join(notebook['cells'][1]['source'])
    assignments=[node for node in ast.parse(source).body if isinstance(node,ast.Assign)
                 and any(isinstance(target,ast.Name) and target.id=='YEAR_PARAMETERS' for target in node.targets)
                 and isinstance(node.value,ast.Call)]
    if len(assignments)!=1:
        raise ValueError('Review the embedded parameter assignment')
    source=source.replace(ast.get_source_segment(source,assignments[0]),
                          'YEAR_PARAMETERS = json.loads('+repr(path.read_text(encoding='utf-8'))+')',1)
    extension=(root/'src/gifp_factor/residual_entry.py').read_text(encoding='utf-8')
    nodes=[ast.get_source_segment(extension,node) for node in ast.parse(extension).body
           if isinstance(node,(ast.Import,ast.FunctionDef))]
    source+='\n\n'+'\n\n'.join(nodes)+"\n\n_base_choose_year_snapshot = choose_year_snapshot\n\ndef choose_year_snapshot(cutoff,parameters=None):\n    return validate_residual_snapshot(_base_choose_year_snapshot(cutoff,parameters))\n"
    if pressure_window==90:
        old="INTERVAL '30 minutes' PRECEDING"
        if source.count(old)!=1:
            raise ValueError('Review the pressure-state window expression')
        source=source.replace(old,"INTERVAL '75 minutes' PRECEDING",1)
    elif pressure_window!=45:
        raise ValueError('Use a registered pressure window')
    namespace={'__name__':'factor_loader'}
    exec(compile(source,identity,'exec'),namespace)
    if model['features']!=list(namespace['FEATURES']) or model['exposure_lag_market_days']!=2:
        raise ValueError('Unexpected residual model features or lag')
    for snapshot in model['snapshots']:
        namespace['choose_year_snapshot'](snapshot['cutoff'])
    metadata=dict(notebook['metadata']['gifp'])
    for key in ('experiment','source_sha256'):
        metadata.pop(key,None)
    metadata.update(parent_experiment='M008',parent_notebook_sha256=digest,
                    parameter_fit_plan=model['plan_id'],model_parameter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    training_source='past_only_authorized_risk_residualized_prefixes',
                    risk_exposure_usage='training_only_two_market_day_lag')
    if model.get('residual_coefficient_weight'):
        metadata.update(residual_coefficient_weight=model['residual_coefficient_weight'],
                        raw_parameter_fit_plan=model['raw_training_plan'],
                        residual_parameter_fit_plan=model['residual_training_plan'],
                        parameter_training_rows_policy=model['training_rows_policy'])
    if pressure_window!=45:
        metadata['pressure_window_minutes']=pressure_window
    target=root/f'notebooks/candidates/{identity}/factor.ipynb'
    if target.exists() and ''.join(json.loads(target.read_text(encoding='utf-8'))['cells'][1]['source'])!=source:
        raise ValueError('Use a new experiment identifier for changed code')
    title='原始与风险残差参数的固定比例组合' if model.get('residual_coefficient_weight') else '按历史风险残差拟合的分时点参数'
    write_notebook(identity,title,source,metadata)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('--experiment',default='M009')
    parser.add_argument('--pressure-window',type=int,default=45)
    args=parser.parse_args()
    build(args.model,args.experiment,args.pressure_window)
