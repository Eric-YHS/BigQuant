"""Build fixed, causal factor-state memory controls from immutable parents."""

import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook


def build():
    root=Path(__file__).resolve().parents[1]
    path=root/'src/gifp_factor/slot_memory.py'
    text=path.read_text(encoding='utf-8')
    extension='\n\n'.join(ast.get_source_segment(text,node) for node in ast.parse(text).body
                            if isinstance(node,(ast.Import,ast.FunctionDef)))
    for identity,parent in [('M014','M011'),('M015','M013')]:
        path=root/f'notebooks/candidates/{parent}/factor.ipynb'
        notebook=json.loads(path.read_text(encoding='utf-8'))
        source=''.join(notebook['cells'][1]['source'])+'\n\n'+extension
        source+='\n\n_memory_base_main = main\n\ndef main(datasources,start_date,end_date):\n    return memory_main(_memory_base_main,datasources,start_date,end_date,.15)\n'
        metadata=dict(notebook['metadata']['gifp'])
        for key in ('experiment','source_sha256'):
            metadata.pop(key,None)
        metadata.update(parent_experiment=parent,parent_notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        one_slot_memory_weight=.15,memory_session_policy='exact_previous_15_minute_slot')
        write_notebook(identity,'保留上一截面十五个百分点的因子状态',source,metadata)


if __name__=='__main__':
    build()
