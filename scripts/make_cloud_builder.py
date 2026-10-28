"""Generate a cloud builder program that reproduces a prepared notebook from M060 exactly."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE = '''"""Build __CANDIDATE__.ipynb on the cloud from the frozen M060 parent."""
import hashlib
import json

PARENT = '/home/aiuser/work/round13_zr/M060.ipynb'
DEST = '/home/aiuser/work/round13_zr/__CANDIDATE__.ipynb'

TITLE = __TITLE__
CELL = __CELL__
EXPECT_CODE = '__EXPECT__'
META = json.loads(__META__)


def code_sha(notebook):
    code = '\\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    return hashlib.sha256(code.encode()).hexdigest()


def main():
    parent = json.loads(open(PARENT, encoding='utf-8').read())
    notebook = json.loads(open(PARENT, encoding='utf-8').read())
    metadata = dict(notebook['metadata'])
    gifp = dict(metadata['gifp'])
    gifp.update(META)
    gifp['parent_notebook_sha256'] = hashlib.sha256(open(PARENT, 'rb').read()).hexdigest()
    gifp['parent_experiment'] = 'M060'
    metadata['gifp'] = gifp
    notebook['metadata'] = metadata
    notebook['cells'] = [
        {'cell_type': 'markdown', 'id': '__LOWER__-00', 'metadata': {}, 'source': TITLE},
        parent['cells'][1],
        {'cell_type': 'code', 'execution_count': None, 'id': '__LOWER__-01', 'metadata': {},
         'outputs': [], 'source': CELL},
    ]
    open(DEST, 'w', encoding='utf-8').write(json.dumps(notebook, ensure_ascii=False, indent=1))
    got = code_sha(notebook)
    print('CODE_SHA', got, flush=True)
    print('MODEL_CELL_SAME', notebook['cells'][1] == parent['cells'][1], flush=True)
    print('FILE_SHA', hashlib.sha256(open(DEST, 'rb').read()).hexdigest(), flush=True)
    if got != EXPECT_CODE:
        raise SystemExit('CODE_MISMATCH ' + got)
    print('BUILD_OK', flush=True)


if __name__ == '__main__':
    main()
'''


def main() -> int:
    local = ROOT / sys.argv[1]
    notebook = json.loads(local.read_text(encoding="utf-8"))
    meta = dict(notebook["metadata"]["gifp"])
    meta = {k: v for k, v in meta.items()
            if k in ("experiment", "kind", "assembly_design")}
    text = (TEMPLATE
            .replace("__CANDIDATE__", notebook["metadata"]["gifp"]["experiment"])
            .replace("__LOWER__", notebook["metadata"]["gifp"]["experiment"].lower())
            .replace("__TITLE__", repr("".join(notebook["cells"][0]["source"])))
            .replace("__CELL__", repr("".join(notebook["cells"][2]["source"])))
            .replace("__EXPECT__", _code_sha(notebook))
            .replace("__META__", repr(json.dumps(meta, ensure_ascii=False))))
    out = ROOT / ".local" / f"prog_build_{notebook['metadata']['gifp']['experiment'].lower()}.py"
    out.write_text(text, encoding="utf-8")
    print(json.dumps({"out": str(out), "code_sha256": _code_sha(notebook)}, indent=2))
    return 0


def _code_sha(notebook: dict) -> str:
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    return hashlib.sha256(code.encode()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
