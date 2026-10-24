"""Keep M008's model and extend its passive-pressure state to ninety minutes."""

import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook


def build():
    root=Path(__file__).resolve().parents[1]
    parent=root/'notebooks/candidates/M008/factor.ipynb'
    digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    if digest!='82adccfc4b051af6107dcb437a91f4782cb68d7727c74008c40b7bc7f516a34c':
        raise ValueError('The frozen M008 source changed')
    notebook=json.loads(parent.read_text(encoding='utf-8'))
    source=''.join(notebook['cells'][1]['source'])
    old="INTERVAL '30 minutes' PRECEDING"
    if source.count(old)!=1:
        raise ValueError('Review the pressure-state expression')
    source=source.replace(old,"INTERVAL '75 minutes' PRECEDING",1)
    metadata=dict(notebook['metadata']['gifp'])
    for key in ('experiment','source_sha256'):
        metadata.pop(key,None)
    metadata.update(parent_experiment='M008',parent_notebook_sha256=digest,pressure_window_minutes=90,
                    pressure_reference='B005_90_minute_causal_state')
    write_notebook('M011','M008 模型与九十分钟盘口压力状态',source,metadata)


if __name__=='__main__':
    build()
