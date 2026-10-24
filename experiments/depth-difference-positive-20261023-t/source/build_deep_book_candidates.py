"""Package predeclared deep-book factors; preserve all existing candidate files."""

import ast
import hashlib
from pathlib import Path

import nbformat


def build():
    root = Path(__file__).resolve().parents[1]
    baseline = (root / 'src/gifp_factor/baseline.py').read_text(encoding='utf-8')
    extension = (root / 'src/gifp_factor/deep_book.py').read_text(encoding='utf-8')
    helpers = [ast.get_source_segment(baseline, node) for node in ast.parse(baseline).body
               if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign))
               or isinstance(node, ast.FunctionDef) and node.name in ('_bounds', '_table', 'validate_factor', 'main')]
    sql = next(ast.get_source_segment(extension, node) for node in ast.parse(extension).body
               if isinstance(node, ast.FunctionDef) and node.name == 'build_sql')
    for name, kind, direction, title in [('F014', 'far_depth_smooth3', -1, '第四至十档压力取反'),
                               ('F015', 'far_near_difference_smooth3', -1, '远端与近端压力差取反'),
                               ('F016', 'far_depth_smooth3', 1, '第四至十档正向压力'),
                               ('F017', 'far_near_difference_smooth3', 1, '远端与近端压力差')]:
        target = root / f'notebooks/candidates/{name}/factor.ipynb'
        if target.exists():
            print(f'Preserved frozen {name}')
            continue
        source = '\n\n'.join([*helpers, sql]) + f'\n\nFACTOR_KIND = {kind!r}\n'
        old = '    return pd.concat(parts, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)'
        new = '    result = pd.concat(parts, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)\n    result["factor"] *= -1\n    return result'
        if source.count(old) != 1:
            raise ValueError('Review the main return')
        source = source.replace(old, new, 1) if direction == -1 else source
        nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f'# {name} · {title}'),
                                            nbformat.v4.new_code_cell(source)], metadata={
            'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
            'language_info': {'name': 'python'}, 'gifp': {
                'experiment': name, 'kind': kind, 'direction': direction, 'window_minutes': 45,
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
    build()
