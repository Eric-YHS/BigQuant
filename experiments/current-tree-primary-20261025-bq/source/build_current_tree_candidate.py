"""Create M033 from the frozen current-response base and mature tree source."""

import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook

ROOT = Path(__file__).resolve().parents[1]
SPEC = {'base': .75, 'lin': 0., 'gb': .25, 'memory': 0., 'delta_limit': .5}


def notebook_source(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    return '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')


def extract_function(source, name):
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(source, node)


def compose_source(current, tree_parent):
    functions = [extract_function(tree_parent, name) for name in
                 ['tree_components_main', 'cross_section_zscore', 'blend_components', 'blend_main']]
    return current + '\n\n_current_main = main\n\n' + '\n\n'.join(functions) + '\n\nBLEND_SPEC = ' + repr(SPEC) + '''

def main(datasources, start_date, end_date):
    return blend_main(_current_main, tree_components_main, datasources, start_date, end_date, BLEND_SPEC)
'''


def build():
    current = ROOT / 'notebooks/candidates/M027/factor.ipynb'
    tree = ROOT / 'notebooks/candidates/M031/factor.ipynb'
    source = compose_source(notebook_source(current), notebook_source(tree))
    ast.parse(source)
    write_notebook('M033', '当前截面响应与低幅成熟树差分', source, {
        'kind': 'current_response_mature_tree_bounded_delta', 'blend': SPEC,
        'current_base_experiment': 'M027', 'tree_source_experiment': 'M031',
        'parent_notebook_sha256': {'M027': hashlib.sha256(current.read_bytes()).hexdigest(),
                                   'M031': hashlib.sha256(tree.read_bytes()).hexdigest()},
        'parameter_availability': 'seal_year_February_1',
        'early_dates': 'cross_section_normalized_M027_fallback',
        'tree_lookback_calendar_days': 60,
        'end_date_convention': 'date_only_includes_complete_day_datetime_exact',
        'hypothesis': 'Retain current-response risk behavior while adding a bounded mature-tree correction.',
    })


if __name__ == '__main__':
    build()
