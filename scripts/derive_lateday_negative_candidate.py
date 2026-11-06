"""Derive a causal W070 candidate with a signed late-day frozen-head mask."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'submissions'/'W070-20261105-prepared'/'W070.ipynb'
CELL = """# --- signed late-day frozen-head diagnostic candidate ---
# Activates W070's already-computed causal frozen head only on 13:15..15:00
# slots with a fixed negative weight. No new data source, query, label, fit,
# or time arithmetic is introduced.
import pandas as _hs_pd
HEAD_W = -0.25
HEAD_ALLOWED_SLOTS = tuple(range(10, 16))
_hs_original_head_z = _head_z

def _hs_masked_head_z(frame, columns):
    out = _hs_original_head_z(frame, columns)
    if 'head' in columns:
        slots = _hs_pd.to_datetime(out['date']).dt.strftime('%H%M').map(
            {t: i for i, t in enumerate(SLOT_TIMES)})
        out.loc[~slots.isin(HEAD_ALLOWED_SLOTS), 'head'] = 0.0
    return out

_head_z = _hs_masked_head_z
_hs_inner_main = main

def main(datasources, start_date, end_date):
    BLEND_WEIGHTS['head'] = float(HEAD_W)
    return _hs_inner_main(datasources, start_date, end_date)
"""
def code(nb): return '\n'.join(''.join(c.get('source',[])) for c in nb['cells'] if c.get('cell_type')=='code')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--name',default='W075');a=ap.parse_args()
 nb=json.loads(PARENT.read_text(encoding='utf-8')); parent=PARENT.read_bytes(); before=sum(c.get('cell_type')=='code' for c in nb['cells'])
 nb['cells'].append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':CELL.splitlines(keepends=True)})
 outdir=ROOT/'submissions'/(a.name+'-20261106-prepared');outdir.mkdir(exist_ok=True)
 path=outdir/(a.name+'.ipynb');path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
 b={'candidate':a.name,'derived_from':'W070-20261105-prepared/W070.ipynb','parent_file_sha256':hashlib.sha256(parent).hexdigest(),'parent_code_sha256':hashlib.sha256(code(json.loads(PARENT.read_text(encoding='utf-8'))).encode()).hexdigest(),'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(code(json.loads(path.read_text(encoding='utf-8'))).encode()).hexdigest(),'overrides':{'BLEND_WEIGHTS[head]':-0.25,'HEAD_ALLOWED_SLOTS':'13:15-15:00'},'code_cells_before':before,'code_cells_after':before+1,'decision':'prepared only; no submission pending multi-window and runtime gates'}
 (outdir/'build.json').write_text(json.dumps(b,ensure_ascii=False,indent=1),encoding='utf-8');print(json.dumps(b,ensure_ascii=False,indent=1))
if __name__=='__main__':main()
