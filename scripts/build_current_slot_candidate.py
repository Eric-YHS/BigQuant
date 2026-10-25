"""Restore the current-slot response using the tested complete-day context."""

import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook


def build():
    root = Path(__file__).resolve().parents[1]
    parent = root / 'notebooks/candidates/M016/factor.ipynb'
    nb = json.loads(parent.read_text(encoding='utf-8'))
    source = ''.join(nb['cells'][1]['source'])
    old = 'return day_memory_main(_memory_base_main,datasources,start_date,end_date,.15)'
    if source.count(old) != 1:
        raise ValueError('Review the complete-day wrapper')
    source = source.replace(old, 'return day_memory_main(_memory_base_main,datasources,start_date,end_date,0.)', 1)
    metadata = dict(nb['metadata']['gifp'])
    for key in ['experiment', 'source_sha256']:
        metadata.pop(key, None)
    metadata.update(parent_experiment='M016', parent_notebook_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                    one_slot_memory_weight=0., objective='recover_current_response_after_public_Sharpe_and_drawdown_degradation',
                    benchmark_formula='M013_with_complete_first_day_context')
    write_notebook('M027', '恢复当前截面响应的完整首日版本', source, metadata)


if __name__ == '__main__':
    build()
