"""Embed the causal monthly CPU learner into independent candidate notebooks."""

import ast
import argparse
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook


def build(refresh_unvalidated=False):
    root = Path(__file__).resolve().parents[1]
    baseline = (root / 'src/gifp_factor/baseline.py').read_text(encoding='utf-8')
    extension = (root / 'src/gifp_factor/adaptive_cpu.py').read_text(encoding='utf-8')
    helpers = [ast.get_source_segment(baseline, node) for node in ast.parse(baseline).body
               if isinstance(node, ast.Import)
               or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SECTION_TIMES' for t in node.targets)
               or isinstance(node, ast.FunctionDef) and node.name in ('_bounds','_table','validate_factor')]
    functions = [ast.get_source_segment(extension, node) for node in ast.parse(extension).body
                 if isinstance(node, (ast.Import, ast.Assign, ast.FunctionDef))]
    prefix = '\n\n'.join([*helpers, *functions])
    for name, weight in [('M001', 1.), ('M002', .25)]:
        target = root / f'notebooks/candidates/{name}/factor.ipynb'
        if target.exists() and refresh_unvalidated:
            planned = any(case.get('experiment')==name for path in (root/'configs').glob('*.json')
                          for case in json.loads(path.read_text(encoding='utf-8')).get('cases', []))
            evaluated = any(case.get('experiment')==name for path in (root/'experiments').glob('*/results.json')
                            for case in json.loads(path.read_text(encoding='utf-8')).get('completed', []))
            if planned or evaluated or list((root/'submissions').glob(f'{name}-*/manifest.json')):
                raise ValueError('Register a new identifier for planned or evaluated code')
            target.unlink()
        source = prefix+f'\n\nMODEL_WEIGHT = {weight!r}\n'
        write_notebook(name, '按月学习的成熟历史收益预测', source, {
            'kind': 'causal_cpu_model', 'model_weight': weight, 'window_minutes': 45,
            'training_market_days': 127, 'minimum_training_rows': 50000,
            'minimum_training_days': 20, 'minimum_label_names': 180,
            'training_source': 'matured_injected_bar_prices',
            'monthly_cutoff': 'month_start', 'random_seed': 20261023,
            'model_parameters': {'learning_rate': .05, 'max_iter': 50, 'max_leaf_nodes': 15,
                                 'min_samples_leaf': 1000, 'l2_regularization': 20.,
                                 'max_bins': 63, 'early_stopping': False},
            'extension_source_sha256': hashlib.sha256(extension.encode()).hexdigest(),
        })


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-unvalidated', action='store_true')
    build(parser.parse_args().refresh_unvalidated)
