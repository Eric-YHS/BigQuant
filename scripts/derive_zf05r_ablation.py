"""Derive the parameter-only ZF05r ablation from clean W070."""
from __future__ import annotations
import argparse, copy, hashlib, json
from pathlib import Path

CELL = r'''# --- strict-causal ZF05r parameter-only ablation ---
# All changes are fixed globals consumed by the already-audited W070 pipeline.
TRIM_MIDDLE = 0.37
TILT_K = -0.6
EWMA_ALPHA = 1.0
'''

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', default='submissions/W070-20261105-prepared/W070.ipynb')
    ap.add_argument('--output', default='submissions/W080-20261113-prepared/W080.ipynb')
    a = ap.parse_args()
    parent = Path(a.parent)
    nb = copy.deepcopy(json.loads(parent.read_text(encoding='utf-8')))
    nb['cells'].append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],
                        'source':CELL.splitlines(keepends=True)})
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(json.dumps({'candidate':'W080','parent':str(parent),'output':str(out),
                      'cells':len(nb['cells']),'file_sha256':hashlib.sha256(out.read_bytes()).hexdigest()},
                     ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
