"""Rewrite BLEND_SPEC (base/tree weight, component weights, memory) in the studio VM.

The final M060 factor is ``base_weight * z(old ensemble) + tree_weight * z(trees)``.
Only the tree side was ever swept; the base/tree ratio itself is a free knob.

Usage: python vm_blend_spec.py <parent.ipynb> <out.ipynb> <base_weight> <tree_weight> [memory] [identifier]
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

SPEC_RE = re.compile(r"^(\s*)BLEND_SPEC = (\{[^\n]*\})\s*$", re.MULTILINE)


def main() -> None:
    parent, out = Path(sys.argv[1]), Path(sys.argv[2])
    base_weight, tree_weight = float(sys.argv[3]), float(sys.argv[4])
    memory = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    identifier = sys.argv[6] if len(sys.argv) > 6 else out.stem

    raw = parent.read_bytes()
    notebook = json.loads(raw.decode('utf-8'))
    codes = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    if not codes:
        raise SystemExit('no code cell')
    cell = None
    for candidate in codes:
        if 'BLEND_SPEC =' in ''.join(candidate['source']):
            cell = candidate
    if cell is None:
        raise SystemExit('no cell defines BLEND_SPEC')
    source = ''.join(cell['source'])

    hits = list(SPEC_RE.finditer(source))
    if len(hits) != 1:
        raise SystemExit(f'BLEND_SPEC literal count {len(hits)}')
    spec = ast.literal_eval(hits[0].group(2))
    spec['base_weight'] = base_weight
    spec['tree_weight'] = tree_weight
    spec['memory'] = memory
    replacement = f'{hits[0].group(1)}BLEND_SPEC = {spec!r}'
    source = source[:hits[0].start()] + replacement + source[hits[0].end():]
    ast.parse(source)

    cell['source'] = source.splitlines(keepends=True)
    notebook['metadata'].setdefault('gifp', {})['experiment'] = identifier
    notebook['metadata']['gifp']['blend_spec'] = spec
    notebook['metadata']['gifp']['source_sha256'] = hashlib.sha256(source.encode()).hexdigest()
    notebook['metadata']['gifp']['parent_file_sha256'] = hashlib.sha256(raw).hexdigest()

    payload = json.dumps(notebook, ensure_ascii=False, indent=1, sort_keys=True)
    with open(out, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(payload + '\n')
    print(json.dumps({'out': str(out), 'spec': spec,
                      'file_sha256': hashlib.sha256(Path(out).read_bytes()).hexdigest(),
                      'code_sha256': notebook['metadata']['gifp']['source_sha256'],
                      'bytes': Path(out).stat().st_size}, indent=2))


if __name__ == '__main__':
    main()
