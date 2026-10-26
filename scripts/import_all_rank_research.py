"""Accept M060 actual five-window research and exact original M036 control replay."""
import argparse
import json
from pathlib import Path
import ast,hashlib
_path=Path(__file__).with_name('import_full135_research.py');_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='218520361093ca7960c44bfb5a1de03f2144e05dcb11006e376a32a647c5d988':raise ValueError('Pinned aggregate acceptance differs')
_tree=ast.parse(_raw.decode('utf-8'))
_tree.body=[n for n in _tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
exec(compile(_tree,str(_path),'exec'),globals())
_base_validate=validate;_base_accept=accept
from run_all_rank_research import WINDOWS,BASE_SHA,CONTROL_SHA,control_evidence

def validate(state,plan):
    _base_validate(state,plan)
    if plan['candidate']!='M060' or plan['windows']!=WINDOWS or state['factor_caches']['M036']['sha256']!=CONTROL_SHA:
        raise ValueError('Require all actual M060 windows and exact M036 scored rows')

def accept(state_path,plan_path):
    plan=json.loads(Path(plan_path).read_bytes());folder=ROOT/'experiments'/plan['plan_id']/'source'
    previous=control_evidence(plan,folder)
    state=json.loads(Path(state_path).read_bytes());validate(state,plan)
    for record in state['completed']:
        if record['experiment']=='M036':
            original=next(r for r in previous['completed'] if r['case_id']==record['case_id'])
            if any(record[k]!=original[k] for k in ['rows','sections','start','end']) or any(abs(record['metrics'][k]-original['metrics'][k])>1e-5 for k in METRICS):
                raise ValueError('Exact M036 control metric replay differs from DK')
    return _base_accept(state_path,plan_path)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('state');p.add_argument('--plan',required=True)
    a=p.parse_args();print(accept(a.state,a.plan))
