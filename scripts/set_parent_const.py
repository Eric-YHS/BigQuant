"""Change one top-level constant in the parent cell of a prepared candidate.

The assembly knobs (`POWER`, `CLIP`, `BLEND_*`, `RISK_*`) live at module scope in the first
code cell.  Editing the JSON by hand is easy to get wrong, so this rewrites exactly one
`NAME = literal` line, refuses to touch anything else, and re-seals the build record.

Usage:
    python scripts/set_parent_const.py --dir submissions/W037-20261102-prepared \
        --name POWER --value 1.35
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--value', required=True)
    args = ap.parse_args()

    out_dir = Path(args.dir)
    notebooks = sorted(out_dir.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise SystemExit('expected exactly one notebook in %s' % out_dir)
    target = notebooks[0]
    notebook = json.loads(target.read_text(encoding='utf-8'))
    before = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in notebook['cells']]

    pattern = re.compile(r'^%s = [^\n]+$' % re.escape(args.name), re.M)
    hits = 0
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        found = pattern.findall(source)
        if not found:
            continue
        if len(found) != 1:
            raise SystemExit('constant %s appears %d times in one cell' % (args.name, len(found)))
        source = pattern.sub('%s = %s' % (args.name, args.value), source)
        cell['source'] = source.splitlines(keepends=True)
        hits += 1
    if hits != 1:
        raise SystemExit('constant %s found in %d cells' % (args.name, hits))

    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n',
                      encoding='utf-8', newline='\n')
    check = json.loads(target.read_text(encoding='utf-8'))
    after = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in check['cells']]
    changed = [i for i, (x, y) in enumerate(zip(before, after)) if x != y]
    if len(changed) != 1:
        raise SystemExit('expected exactly one changed cell, got %r' % changed)

    code = '\n'.join(''.join(c['source']) for c in check['cells'] if c['cell_type'] == 'code')
    record = json.loads((out_dir / 'build.json').read_text(encoding='utf-8'))
    record.update({
        'cells': len(check['cells']),
        'parent_cells_unchanged': False,
        'changed_cells': changed,
        'file_bytes': target.stat().st_size,
        'crlf': target.read_bytes().count(b'\r\n'),
        'code_sha256': digest(code.encode('utf-8')),
        'file_sha256': digest(target.read_bytes()),
    })
    if args.name == 'POWER':
        record['final_power'] = float(args.value)
    if args.name == 'CLIP':
        record['final_clip'] = float(args.value)
    record['const_edit'] = {'%s' % args.name: args.value}
    (out_dir / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    print(json.dumps({'candidate': record['candidate'], 'const': args.name,
                      'value': args.value, 'changed_cells': changed,
                      'file_sha256': record['file_sha256'],
                      'code_sha256': record['code_sha256']},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
