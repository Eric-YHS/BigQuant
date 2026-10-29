"""Reweight the frozen M060 assembly components without touching the model core.

The M060 kernel blends six components after a per-section z-score:

    COMPONENTS = [('lin','linear',0.5), ('gb','gbdt',1.0), ('clf5','gbdt',1.0),
                  ('clf12','gbdt',1.0), ('clf25','gbdt',1.0)]
    BOOK_WEIGHT = 0.5

Every earlier experiment changed the *post-processing* of the blended factor;
none changed the component weights themselves.  The kernel already emits the
per-component columns (``c_lin``, ``c_gb`` ...), so a pure reweighting is a
two-line patch that needs no retraining and keeps every other byte identical.

Usage::

    python scripts/build_component_candidate.py --identifier W001 \
        --weights lin=0.5,gb=2.0,clf5=1.0,clf12=1.0,clf25=1.0 --book 0.5 \
        --out submissions/W001-20261030-prepared/W001.ipynb
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARENT = ROOT / 'submissions/M060-20261026-prepared/M060.ipynb'
HEADS = ('lin', 'gb', 'clf5', 'clf12', 'clf25')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_notebook(path: Path):
    raw = path.read_bytes()
    value = json.loads(raw.decode('utf-8'))
    cells = [c for c in value['cells'] if c['cell_type'] == 'code']
    source = '\n'.join(''.join(c['source']) for c in cells)
    return raw, value, cells, source


COMPONENTS_RE = re.compile(r"^(\s*)COMPONENTS = (\[[^\n]*?\])(\s*#[^\n]*)?$", re.MULTILINE)
BOOK_RE = re.compile(r"^(\s*)BOOK_WEIGHT = ([0-9.]+)(\s*#[^\n]*)?$", re.MULTILINE)


def patch(source: str, weights: dict, book: float) -> str:
    matches = list(COMPONENTS_RE.finditer(source))
    if len(matches) != 1:
        raise ValueError(f'expected exactly one COMPONENTS literal, found {len(matches)}')
    parsed = ast.literal_eval(matches[0].group(2))
    names = [item[0] for item in parsed]
    if sorted(names) != sorted(HEADS):
        raise ValueError(f'unexpected component names: {names}')
    rebuilt = '[' + ', '.join(
        f"('{name}', '{kind}', {float(weights[name])!r})" for name, kind, _ in parsed) + ']'
    trailing = matches[0].group(3) or ''
    new_line = f'{matches[0].group(1)}COMPONENTS = {rebuilt}{trailing}'
    source = source[:matches[0].start()] + new_line + source[matches[0].end():]

    book_matches = list(BOOK_RE.finditer(source))
    if len(book_matches) != 1:
        raise ValueError(f'expected exactly one BOOK_WEIGHT literal, found {len(book_matches)}')
    new_book = f'{book_matches[0].group(1)}BOOK_WEIGHT = {float(book)!r}{book_matches[0].group(3) or ""}'
    source = source[:book_matches[0].start()] + new_book + source[book_matches[0].end():]
    ast.parse(source)
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True,
                        help='comma separated lin=,gb=,clf5=,clf12=,clf25= weights')
    parser.add_argument('--book', type=float, default=0.5)
    parser.add_argument('--identifier', required=True)
    parser.add_argument('--parent', default=str(DEFAULT_PARENT))
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    weights = {name: 0.0 for name in HEADS}
    for item in args.weights.split(','):
        if not item.strip():
            continue
        key, _, value = item.partition('=')
        key = key.strip()
        if key not in weights:
            raise ValueError(f'unknown component {key}')
        weights[key] = float(value)
    if not any(weights.values()):
        raise ValueError('all component weights are zero')
    if args.book < 0:
        raise ValueError('book weight must be nonnegative')

    parent = Path(args.parent)
    parent_sha = sha256_bytes(parent.read_bytes())
    raw, notebook, cells, source = load_notebook(parent)
    if len(cells) != 1:
        raise ValueError(f'expected a single kernel cell, found {len(cells)}')
    new_source = patch(source, weights, args.book)
    if len(new_source) == len(source):
        pass
    cell = cells[0]
    kernel_line = "".join(cell['source'])
    if kernel_line != source:
        raise ValueError('kernel cell does not equal the joined source')
    cell['source'] = new_source.splitlines(keepends=True)
    notebook['metadata'].setdefault('gifp', {})['experiment'] = args.identifier
    notebook['metadata']['gifp']['component_weights'] = weights
    notebook['metadata']['gifp']['book_weight'] = args.book
    notebook['metadata']['gifp']['source_sha256'] = sha256_bytes(new_source.encode())
    notebook['metadata']['gifp']['parent_file_sha256'] = parent_sha

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(notebook, ensure_ascii=False, indent=1, sort_keys=True)
    with open(out_path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(payload + '\n')

    verify_raw, verify_nb, verify_cells, verify_source = load_notebook(out_path)
    if sha256_bytes(verify_source.encode()) != verify_nb['metadata']['gifp']['source_sha256']:
        raise ValueError('source hash does not round-trip')
    if verify_source == source:
        raise ValueError('assembly patch changed nothing')
    print(json.dumps({
        'identifier': args.identifier,
        'out': str(out_path).replace('\\', '/'),
        'file_sha256': sha256_bytes(verify_raw),
        'code_sha256': verify_nb['metadata']['gifp']['source_sha256'],
        'parent_file_sha256': parent_sha,
        'weights': weights,
        'book': args.book,
        'share': {k: round(v / (sum(weights.values()) + args.book), 4)
                  for k, v in weights.items()},
        'code_bytes_before': len(source.encode()),
        'code_bytes_after': len(verify_source.encode()),
        'crlf': verify_raw.count(b'\r\n'),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
