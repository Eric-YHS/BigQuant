"""Build W078: W075 late-day signed head restricted to the 2024 prediction year."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'submissions'/'W075-20261106-prepared'/'W075.ipynb'
CELL='''# --- 2024-only late-day signed frozen-head diagnostic candidate ---
# The head remains a frozen causal signal.  This calendar mask is fixed before
# evaluation and uses only the prediction timestamp; it adds no data source,
# query, label, fit, or random state.
import pandas as _yr_pd
HEAD_ALLOWED_YEARS = (2024,)
HEAD_ALLOWED_SLOTS_YEAR = tuple(range(10, 16))
_yr_original_head_z = _hs_original_head_z

def _yr_masked_head_z(frame, columns):
    out = _yr_original_head_z(frame, columns)
    if 'head' in columns:
        dt = _yr_pd.to_datetime(out['date'])
        slots = dt.dt.strftime('%H%M').map({t: i for i, t in enumerate(SLOT_TIMES)})
        keep = dt.dt.year.isin(HEAD_ALLOWED_YEARS) & slots.isin(HEAD_ALLOWED_SLOTS_YEAR)
        out.loc[~keep, 'head'] = 0.0
    return out

_head_z = _yr_masked_head_z
'''
def code(nb): return '\n'.join(''.join(c.get('source',[])) for c in nb['cells'] if c.get('cell_type')=='code')
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--name',default='W078'); a=ap.parse_args()
 nb=json.loads(PARENT.read_text(encoding='utf-8')); parent=PARENT.read_bytes(); before=sum(c.get('cell_type')=='code' for c in nb['cells'])
 nb['cells'].append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':CELL.splitlines(keepends=True)})
 outdir=ROOT/'submissions'/(a.name+'-20261108-prepared'); outdir.mkdir(exist_ok=True)
 path=outdir/(a.name+'.ipynb'); path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
 meta={'candidate':a.name,'derived_from':'W075-20261106-prepared/W075.ipynb','parent_file_sha256':hashlib.sha256(parent).hexdigest(),'parent_code_sha256':hashlib.sha256(code(json.loads(PARENT.read_text(encoding='utf-8'))).encode()).hexdigest(),'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(code(json.loads(path.read_text(encoding='utf-8'))).encode()).hexdigest(),'overrides':{'HEAD_ALLOWED_YEARS':[2024],'HEAD_ALLOWED_SLOTS_YEAR':'13:15-15:00','HEAD_W':-0.25},'code_cells_before':before,'code_cells_after':before+1,'decision':'prepared; submit only after static, future, short, full gates'}
 (outdir/'build.json').write_text(json.dumps(meta,ensure_ascii=False,indent=1)+'\n',encoding='utf-8'); print(json.dumps(meta,ensure_ascii=False,indent=1))
if __name__=='__main__': main()

