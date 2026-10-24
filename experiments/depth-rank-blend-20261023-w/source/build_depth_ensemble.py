"""Combine immutable pressure and depth-curve entries with equal current ranks."""

import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook


ROOT = Path(__file__).resolve().parents[1]


def namespace_component(source, prefix):
    tree = ast.parse(source)
    names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    mapping = {name: f'{prefix}_{name}' for name in names}

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id in mapping:
                node.id = mapping[node.id]
            return node

        def visit_FunctionDef(self, node):
            self.generic_visit(node)
            node.name = mapping.get(node.name, node.name)
            return node

    return ast.unparse(ast.fix_missing_locations(Rename().visit(tree)))


def build():
    hashes, sources = {}, []
    for name in ('B004', 'F017'):
        path = ROOT / f'notebooks/candidates/{name}/factor.ipynb'
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        nb = json.loads(path.read_text(encoding='utf-8'))
        source = '\n'.join(''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code')
        sources.append(namespace_component(source, name))
    ensemble = (ROOT / 'src/gifp_factor/ensemble.py').read_text(encoding='utf-8')
    combine = next(ast.get_source_segment(ensemble, node) for node in ast.parse(ensemble).body
                   if isinstance(node, ast.FunctionDef) and node.name == 'combine_ranks')
    source = '\n\n'.join([*sources, combine, '''def main(datasources, start_date, end_date):
    components = {
        'B004': B004_main(datasources, start_date, end_date),
        'F017': F017_main(datasources, start_date, end_date),
    }
    result = combine_ranks(components, {'B004': 1.0, 'F017': 1.0})
    expected = pd.concat([frame[['date', 'instrument']] for frame in components.values()],
                         ignore_index=True).drop_duplicates()
    B004_validate_factor(result, expected, start_date, end_date)
    return result
'''])
    write_notebook('C004', '三档反向压力与远近盘口差等权排名组合', source, {
        'kind': 'fixed_rank_ensemble', 'weights': {'B004': 1., 'F017': 1.},
        'window_minutes': 45, 'component_notebook_sha256': hashes,
        'ensemble_source_sha256': hashlib.sha256(ensemble.encode()).hexdigest(),
    })


if __name__ == '__main__':
    build()
