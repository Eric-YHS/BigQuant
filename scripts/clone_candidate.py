"""Clone a prepared candidate into a new candidate name, re-sealing the hashes.

Usage:
    python scripts/clone_candidate.py --src submissions/W035-20261102-prepared \
        --dst submissions/W042-20261102-prepared --name W042
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--name', required=True)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if dst.exists():
        raise SystemExit('destination already exists: %s' % dst)
    dst.mkdir(parents=True)

    notebooks = sorted(src.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise SystemExit('expected exactly one notebook in %s' % src)
    target = dst / (args.name + '.ipynb')
    shutil.copyfile(notebooks[0], target)

    record = json.loads((src / 'build.json').read_text(encoding='utf-8'))
    record['candidate'] = args.name
    record['parent'] = str(notebooks[0])
    record['parent_cells_unchanged'] = True
    record['file_bytes'] = target.stat().st_size
    record['crlf'] = target.read_bytes().count(b'\r\n')
    record['file_sha256'] = digest(target.read_bytes())
    notebook = json.loads(target.read_text(encoding='utf-8'))
    code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    record['code_sha256'] = digest(code.encode('utf-8'))
    record['cells'] = len(notebook['cells'])
    (dst / 'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=1) + '\n',
                                    encoding='utf-8')
    print(json.dumps({'candidate': args.name, 'cells': record['cells'],
                      'file_bytes': record['file_bytes'],
                      'file_sha256': record['file_sha256'],
                      'code_sha256': record['code_sha256']}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
