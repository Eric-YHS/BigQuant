"""Preserve M015's factor formula and make the first-day calculation consistent."""

import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook


def build():
    root=Path(__file__).resolve().parents[1]
    path=root/'notebooks/candidates/M015/factor.ipynb'
    notebook=json.loads(path.read_text(encoding='utf-8'))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!='a205ce4531efa8a296702b8bd93207030ebdd91c2b44e016573408be504a3a8a':
        raise ValueError('M015 changed')
    source=''.join(notebook['cells'][1]['source'])
    old='    result = pd.concat(parts,ignore_index=True)'
    if source.count(old)!=1:
        raise ValueError('Review model coverage capture')
    source=source.replace(old,old+"\n    model_prediction_counts = result.groupby('date').size()",1)
    old="    result.attrs['year_model_audit'] = audits"
    if source.count(old)!=1:
        raise ValueError('Review model audit capture')
    source=source.replace(old,old+"\n    result.attrs['model_prediction_counts'] = model_prediction_counts",1)
    extension=(root/'src/gifp_factor/day_memory.py').read_text(encoding='utf-8')
    source+='\n\n'+'\n\n'.join(ast.get_source_segment(extension,node) for node in ast.parse(extension).body
                                if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef))
                                and not (isinstance(node,ast.ImportFrom) and node.level))
    source+='\n\ndef main(datasources,start_date,end_date):\n    return day_memory_main(_memory_base_main,datasources,start_date,end_date,.15)\n'
    metadata=dict(notebook['metadata']['gifp'])
    for key in ('experiment','source_sha256'):
        metadata.pop(key,None)
    metadata.update(parent_experiment='M015',parent_notebook_sha256=digest,
                    first_day_context='calculate_from_midnight_then_trim',
                    audit_counts='requested_interval_model_rows_before_pressure_combination')
    write_notebook('M016','完整首日上下文的因子状态',source,metadata)


if __name__=='__main__':
    build()
