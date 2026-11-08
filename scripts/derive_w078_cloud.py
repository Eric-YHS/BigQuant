import json
from pathlib import Path
src=Path('/home/aiuser/work/round13_zr/W075.ipynb')
out=Path('/home/aiuser/work/round13_zr/W078.ipynb')
cell='''# --- 2024-only late-day signed frozen-head diagnostic candidate ---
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
nb=json.loads(src.read_text(encoding='utf-8'))
nb['cells'].append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':cell.splitlines(keepends=True)})
out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print('wrote',out, out.stat().st_size)

