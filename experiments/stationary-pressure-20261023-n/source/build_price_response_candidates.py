"""Build fixed independent price-response hypotheses without altering evaluated versions."""

import ast
import argparse
import hashlib
import json
from pathlib import Path

import nbformat


def build(refresh_unvalidated=False):
    root = Path(__file__).resolve().parents[1]
    baseline = (root / 'src/gifp_factor/baseline.py').read_text(encoding='utf-8')
    extension = (root / 'src/gifp_factor/price_response.py').read_text(encoding='utf-8')
    helpers = [ast.get_source_segment(baseline, node) for node in ast.parse(baseline).body
               if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign))
               or isinstance(node, ast.FunctionDef) and node.name in ('_bounds', '_table', 'validate_factor', 'main')]
    sql = next(ast.get_source_segment(extension, node) for node in ast.parse(extension).body
               if isinstance(node, ast.FunctionDef) and node.name == 'build_sql')
    for name, kind, title in [
        ('F012', 'impact_followed_flow_smooth3', '同向队列压力确认的报价移动取反'),
        ('F013', 'stationary_quote_pressure_smooth3', '报价不变时的三档压力取反')]:
        target = root / f'notebooks/candidates/{name}/factor.ipynb'
        if target.exists():
            if not refresh_unvalidated:
                print(f'Preserved frozen {name}')
                continue
            evaluated = any(item.get('experiment') == name
                            for path in (root / 'experiments').glob('*/results.json')
                            for item in json.loads(path.read_text(encoding='utf-8')).get('completed', []))
            planned = any(item.get('experiment') == name
                          for path in (root / 'configs').glob('*.json')
                          for item in json.loads(path.read_text(encoding='utf-8')).get('cases', []))
            if planned or evaluated or list((root / 'submissions').glob(f'{name}-*/manifest.json')):
                raise ValueError(f'{name} is planned, evaluated or frozen; register a new identifier')
        source = '\n\n'.join([*helpers, sql]) + f'\n\nFACTOR_KIND = {kind!r}\n'
        old = '    return pd.concat(parts, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)'
        new = '    result = pd.concat(parts, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)\n    result["factor"] *= -1\n    return result'
        if source.count(old) != 1:
            raise ValueError('Review the baseline main return')
        source = source.replace(old, new, 1)
        nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f'# {name} · {title}'),
                                            nbformat.v4.new_code_cell(source)], metadata={
            'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
            'language_info': {'name': 'python'}, 'gifp': {
                'experiment': name, 'kind': kind, 'direction': -1, 'window_minutes': 45,
                'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                'baseline_source_sha256': hashlib.sha256(baseline.encode()).hexdigest(),
                'extension_source_sha256': hashlib.sha256(extension.encode()).hexdigest(),
                'availability_policy': 'exclude_1130_and_1500_source_bars'}})
        for i, cell in enumerate(nb.cells):
            cell.id = f'{name.lower()}-{i:02d}'
        nbformat.validate(nb)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(nbformat.writes(nb), encoding='utf-8')
        print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-unvalidated', action='store_true')
    build(parser.parse_args().refresh_unvalidated)
