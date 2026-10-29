"""Embed freshly trained annual parameters into the frozen M060 kernel.

The M060 submission is the current best public score holder.  Its assembly and
post-processing logic is exhausted, so the only remaining lever is the model
core.  This builder keeps every byte of M060 intact except the two parameter
literals ``LINEAR`` and ``GBDT`` inside ``tree_components_main``, which are
replaced by the values produced by a new training run.

Usage::

    python scripts/build_swapped_candidate.py <parameters.json> \
        --parent submissions/M060-20261026-prepared/M060.ipynb \
        --out submissions/R001-20261030-prepared/R001.ipynb \
        --identifier R001
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

PARENT_SHA = 'none'
HEADS = ('gb', 'clf5', 'clf12', 'clf25')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_notebook(path: Path):
    raw = path.read_bytes()
    value = json.loads(raw.decode('utf-8'))
    code_cells = [c for c in value['cells'] if c['cell_type'] == 'code']
    source = '\n'.join(''.join(c['source']) for c in code_cells)
    return raw, value, code_cells, source


def linear_literals(model: dict, keep=None):
    """Return the LINEAR entries a parameters file provides, limited to ``keep`` years."""
    features = list(model['features'])
    linear = {}
    for record in model['seals']:
        year = int(record['seal'])
        if keep is not None and year not in keep:
            continue
        table = record.get('linear')
        if table is None:
            continue
        if sorted(table) != sorted(features):
            raise ValueError(f'linear head for {year} does not cover the 135 features')
        for key in features:
            if len(table[key]) != 16:
                raise ValueError(f'linear head {year}/{key} has {len(table[key])} slots')
        linear[year, 'lin'] = {k: list(table[k]) for k in features}
    return linear


def tree_literals(model: dict, keep=None):
    """Return the GBDT blobs a parameters file provides, limited to ``keep`` years."""
    trees = {}
    for record in model['seals']:
        year = int(record['seal'])
        if keep is not None and year not in keep:
            continue
        if 'trees' not in record:
            continue
        if isinstance(record['trees'], list):
            # symmetric LambdaRank exports one top/reverse ensemble per seal; the kernel reads it as the gb head
            arrays = [[t['feat'], t['thr'], t['left'], t['right'], t['leaf']]
                      for t in record['trees']]
            trees[year, 'gb'] = base64.b64encode(zlib.compress(json.dumps(
                arrays, separators=(',', ':'), allow_nan=False).encode())).decode()
            continue
        for name in HEADS:
            if name not in record['trees']:
                continue
            arrays = [[t['feat'], t['thr'], t['left'], t['right'], t['leaf']]
                      for t in record['trees'][name]]
            blob = base64.b64encode(zlib.compress(json.dumps(
                arrays, separators=(',', ':'), allow_nan=False).encode())).decode()
            trees[year, name] = blob
    return trees


def model_literals(model: dict):
    """Return the (LINEAR, GBDT) literals exactly as the kernel expects them."""
    return linear_literals(model), tree_literals(model), list(model['features'])


def merge_literals(existing: dict, incoming: dict, name: str):
    """Overlay ``incoming`` on ``existing`` so untouched seals stay byte-identical."""
    if not incoming:
        raise ValueError(f'parameters provide no {name} entries for the requested seals')
    merged = dict(incoming)
    for key, value in existing.items():
        merged.setdefault(key, value)
    return merged


def replace_literals(source: str, linear: dict, trees: dict):
    parsed = ast.parse(source)
    functions = [n for n in parsed.body if isinstance(n, ast.FunctionDef)
                 and n.name == 'tree_components_main']
    if len(functions) != 1:
        raise ValueError('expected exactly one tree_components_main entrypoint')
    body = functions[0].body
    replacements = []
    for name, value in (('LINEAR', linear), ('GBDT', trees)):
        nodes = [n for n in body if isinstance(n, ast.Assign)
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name]
        if len(nodes) != 1:
            raise ValueError(f'expected exactly one {name} payload in the kernel')
        node = nodes[0]
        if not isinstance(node.value, ast.Dict):
            raise ValueError(f'{name} is not a dict literal')
        replacements.append((node.lineno, node.end_lineno,
                             '    ' + name + ' = ' + repr(value)))
    lines = source.splitlines()
    for first, last, text in sorted(replacements, reverse=True):
        lines[first - 1:last] = [text]
    result = '\n'.join(lines)
    ast.parse(result)
    return result


def rewrite(notebook, cells, kernel_source: str, model: dict, params_sha: str, parent_sha: str):
    """Write ``kernel_source`` back into the kernel cell and refresh metadata.

    Parents may carry an extra assembly cell after the kernel (M070/M077 style).
    Only the kernel cell is touched; the assembly cell is preserved verbatim.
    """
    kernel = max(cells, key=lambda c: len(''.join(c['source'])))
    joined_before = sum(len(''.join(c['source'])) for c in cells)
    if len(''.join(kernel['source'])) < 100000:
        raise ValueError('kernel cell looks wrong; refusing to rewrite')
    if len(''.join(kernel['source'])) < 0.98 * joined_before:
        raise ValueError('kernel cell does not dominate the notebook code')
    kernel['source'] = [line + '\n' for line in kernel_source.split('\n')]
    kernel['source'][-1] = kernel['source'][-1].rstrip('\n')
    if ''.join(kernel['source']) != kernel_source:
        raise ValueError('cell round-trip lost characters')
    joined_after = '\n'.join(''.join(c['source']) for c in cells)
    meta = notebook['metadata'].setdefault('gifp', {})
    meta['source_sha256'] = sha256_bytes(joined_after.encode())
    meta['kernel_source_sha256'] = sha256_bytes(kernel_source.encode())
    meta['kind'] = 'annual_parameter_swap'
    meta['parent_notebook_sha256'] = parent_sha
    meta['parameters_sha256'] = params_sha
    meta['parameters_plan_id'] = model.get('plan_id')
    meta['parameters_rounds'] = model.get('num_boost_round')
    meta['parameters_training_provenance'] = model.get('provenance')
    meta['parameter_seals'] = sorted(int(s['seal']) for s in model['seals'])
    return notebook


def kernel_literals(source: str):
    """Read the parent kernel's current LINEAR and GBDT dictionaries."""
    parsed = ast.parse(source)
    functions = [n for n in parsed.body if isinstance(n, ast.FunctionDef)
                 and n.name == 'tree_components_main']
    if len(functions) != 1:
        raise ValueError('expected exactly one tree_components_main entrypoint')
    found = {}
    for node in functions[0].body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ('LINEAR', 'GBDT'):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    if set(found) != {'LINEAR', 'GBDT'}:
        raise ValueError('parent kernel is missing one parameter literal')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parameters')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--identifier', required=True)
    parser.add_argument('--seals', default='', help='comma separated seal years to replace')
    parser.add_argument('--trees-only', action='store_true')
    parser.add_argument('--linear-only', action='store_true')
    parser.add_argument('--heads', default='', help='comma separated heads to replace, e.g. gb')
    args = parser.parse_args()

    params_path = Path(args.parameters)
    parent_path = Path(args.parent)
    raw, notebook, cells, source = load_notebook(parent_path)
    parent_sha = sha256_bytes(raw)
    kernel = max(cells, key=lambda c: len(''.join(c['source'])))
    kernel_source = ''.join(kernel['source'])

    model = json.loads(params_path.read_text(encoding='utf-8'))
    params_sha = sha256_bytes(params_path.read_bytes())
    if model.get('status') != 'complete':
        raise ValueError('parameters are not complete: ' + str(model.get('status')))

    keep = None
    if args.seals:
        keep = {int(item) for item in args.seals.split(',') if item.strip()}
    linear = linear_literals(model, keep)
    trees = tree_literals(model, keep)
    if args.heads:
        wanted = {item.strip() for item in args.heads.split(',') if item.strip()}
        trees = {k: v for k, v in trees.items() if k[1] in wanted}
    if args.trees_only:
        linear = {}
    if args.linear_only:
        trees = {}
    current = kernel_literals(kernel_source)
    if linear:
        linear = merge_literals(current['LINEAR'], linear, 'LINEAR')
    else:
        linear = current['LINEAR']
    if trees:
        trees = merge_literals(current['GBDT'], trees, 'GBDT')
    else:
        trees = current['GBDT']
    features = list(model['features'])
    new_kernel = replace_literals(kernel_source, linear, trees)
    notebook['metadata']['gifp']['experiment'] = args.identifier
    notebook = rewrite(notebook, cells, new_kernel, model, params_sha, parent_sha)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(notebook, ensure_ascii=False, indent=1, sort_keys=True)
    with open(out_path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(payload + '\n')

    verify_raw, verify_nb, _, verify_source = load_notebook(out_path)
    meta = verify_nb['metadata']['gifp']
    if sha256_bytes(verify_source.encode()) != meta['source_sha256']:
        raise ValueError('source hash does not round-trip')
    tree_counts = {}
    for key, blob in trees.items():
        trees_in = json.loads(zlib.decompress(base64.b64decode(blob)))
        tree_counts[f'{key[0]}-{key[1]}'] = len(trees_in)
    old_nb = json.loads(raw.decode('utf-8'))
    if len(old_nb['cells']) != len(verify_nb['cells']):
        raise ValueError('cell count changed')

    print(json.dumps({
        'identifier': args.identifier,
        'out': str(out_path).replace('\\', '/'),
        'file_sha256': sha256_bytes(verify_raw),
        'code_sha256': meta['source_sha256'],
        'parent_file_sha256': parent_sha,
        'parameters_sha256': params_sha,
        'parameters_plan_id': model.get('plan_id'),
        'seals': sorted(linear.keys() and {int(s['seal']) for s in model['seals']}),
        'heads': sorted({name for _, name in trees}),
        'trees_per_head': tree_counts,
        'code_bytes_before': len(source.encode()),
        'code_bytes_after': len(verify_source.encode()),
        'crlf': verify_raw.count(b'\r\n'),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
