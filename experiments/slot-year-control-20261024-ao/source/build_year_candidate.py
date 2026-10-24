"""Embed dated prefix parameters with an explicit past-only selector."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook


def build(model_path):
    root=Path(__file__).resolve().parents[1]
    path=Path(model_path)
    model=json.loads(path.read_text(encoding='utf-8'))
    parent=root/'notebooks/candidates/M006/factor.ipynb'
    digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    if digest!=model['feature_notebook_sha256']:
        raise ValueError('Parameter features differ from the frozen parent')
    notebook=json.loads(parent.read_text(encoding='utf-8'))
    source=''.join(notebook['cells'][1]['source'])
    if source.count('def fit_slot_weights(')!=1 or source.count("result.attrs['slot_model_audit']")!=1:
        raise ValueError('Review the parent fitting and audit entrypoints')
    source=source.replace('def fit_slot_weights(','def _rolling_fit_slot_weights(',1)
    source=source.replace("result.attrs['slot_model_audit']","result.attrs['year_model_audit']",1)
    extension=(root/'src/gifp_factor/year_model.py').read_text(encoding='utf-8')
    nodes=[ast.get_source_segment(extension,node) for node in ast.parse(extension).body
           if isinstance(node,(ast.Import,ast.Assign,ast.FunctionDef))]
    source+='\n\n'+'\n\n'.join(nodes)+'\n\nYEAR_PARAMETERS = json.loads('+repr(path.read_text(encoding='utf-8'))+')\n'
    namespace={'__name__':'factor_loader'}
    exec(compile(source,'M007','exec'),namespace)
    if list(namespace['FEATURES'])!=model['features']:
        raise ValueError('Prefix feature order differs')
    for snapshot in model['snapshots']:
        namespace['choose_year_snapshot'](snapshot['cutoff'])
    metadata=dict(
        kind='causal_year_model',pressure_weight=.25,window_minutes=15,feature_count=48,
        parameter_cutoffs=[snapshot['cutoff'] for snapshot in model['snapshots']],
        parameter_fit_plan=model['plan_id'],model_parameter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        parent_notebook_sha256=digest,minimum_training_days=20,minimum_label_names=180,
        training_source='authorized_matured_bar_prefixes',parameter_selection='latest_cutoff_not_later_than_month_start')
    write_notebook('M007','按年封存的成熟历史分时点参数',source,dict(metadata))
    old="    output['fallback'] = -output['dev_l5']"
    new=old+"\n    with np.errstate(all='ignore'):\n        quote_pressure = -np.log(panel.mat('mid_last',np.float64)/(panel.mat('a_l5',np.float64)/panel.mat('v_l5',np.float64)))\n    output['closing_quote'] = section_zscore(quote_pressure)[panel.ti,panel.ci]"
    if source.count(old)!=1:
        raise ValueError('Review the feature overlay entrypoint')
    overlay=source.replace(old,new,1)
    old="    prediction['factor'] = np.where(trained,score,prediction.fallback)"
    new=old+"\n    closing = prediction.date.dt.strftime('%H%M').isin(('1130','1500'))\n    grouped = prediction.groupby('date').factor\n    count = grouped.transform('count')\n    model_rank = (grouped.rank(method='average')-(count+1)/2)/count\n    grouped_quote = prediction.groupby('date').closing_quote\n    quote_rank = (grouped_quote.rank(method='average')-(count+1)/2)/count\n    prediction.loc[closing,'factor'] = .5*model_rank[closing]+.5*quote_rank[closing]"
    if overlay.count(old)!=1:
        raise ValueError('Review the prediction overlay entrypoint')
    overlay=overlay.replace(old,new,1)
    write_notebook('M008','长期参数与收盘前已知报价压力',overlay,dict(metadata,closing_quote_weight=.5,
                   closing_quote_times=['11:30','15:00'],closing_quote_source='last_valid_pre_nominal_mid_relative_to_last_five_available_minute_vwap'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    build(parser.parse_args().model)
