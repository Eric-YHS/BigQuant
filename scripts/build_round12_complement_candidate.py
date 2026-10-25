"""Build M032 with a smaller shared linear/tree correction to M008."""

import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook

ROOT = Path(__file__).resolve().parents[1]
SPEC = {'tree_weight': .25, 'delta_limit': .25}


def build():
    parent = ROOT / 'notebooks/candidates/M031/factor.ipynb'
    nb = json.loads(parent.read_text(encoding='utf-8'))
    source = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    marker = '\n\nBLEND_SPEC = '
    if source.count(marker) != 1:
        raise ValueError('Review the parent final entrypoint boundary')
    prefix, _ = source.split(marker)
    helper_path = ROOT / 'src/gifp_factor/round12_complement.py'
    helper = helper_path.read_text(encoding='utf-8')
    helper = '\n\n'.join(ast.get_source_segment(helper, node) for node in ast.parse(helper).body
                         if isinstance(node, (ast.Import, ast.FunctionDef)))
    source = prefix + '\n\n' + helper + '\n\nBLEND_SPEC = ' + repr(SPEC) + '''

# The shared aggregate runner calls the candidate namespace's blend_components.
blend_components = consensus_components

def main(datasources, start_date, end_date):
    return consensus_main(_base_main, tree_components_main, datasources, start_date, end_date, BLEND_SPEC)
'''
    ast.parse(source)
    write_notebook('M032', '线性与树回归一致修正', source, {
        'kind': 'bounded_consensus_model_correction', 'blend': SPEC,
        'parent_experiment': 'M031',
        'parent_notebook_sha256': hashlib.sha256(parent.read_bytes()).hexdigest(),
        'complement_source_sha256': hashlib.sha256(helper_path.read_bytes()).hexdigest(),
        'formula': 'zbase + clip(sign(dgb)*min(abs(dlin),abs(dgb)) if signs agree else 0, -.25, .25)',
        'delta_definition': 'dlin=.25*(linear-zbase); dgb=.25*(gbdt-zbase)',
        'parameter_availability': 'seal_year_February_1', 'early_dates': 'M008_fallback',
        'model_training_provenance_review': 'Inherited full-period feature-availability selection remains under review',
        'evaluation_status': 'unevaluated',
    })


if __name__ == '__main__':
    build()
