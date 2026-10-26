"""Accept M059 versus M055 official early research with frozen cache lineage."""

import ast
import hashlib
from pathlib import Path


_path=Path(__file__).with_name('import_full135_research.py');_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='218520361093ca7960c44bfb5a1de03f2144e05dcb11006e376a32a647c5d988':
    raise ValueError('Complete official aggregate importer dependency differs')
_tree=ast.parse(_raw.decode('utf-8'))
_tree.body=[n for n in _tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_changes=dict(control=0,primary=0)
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Constant) and _node.value=='M036':_node.value='M055';_changes['control']+=1
    elif isinstance(_node,ast.Constant) and isinstance(_node.value,str) and 'PRIMARY24_25' in _node.value:
        _node.value=_node.value.replace('PRIMARY24_25','PRIMARY22_23');_changes['primary']+=1
if _changes!=dict(control=2,primary=1):raise ValueError('Review exact strong-control aggregate boundaries')
exec(compile(_tree,str(_path),'exec'),globals())
_base_validate=validate;_base_accept=accept

from run_early_rank_research import START,END,WINDOWS,BASE_SHA,CONTROL_SHA,verify_evidence


def validate(state,plan):
    _base_validate(state,plan)
    if (plan['candidate']!='M059' or plan['calculation_window']!=dict(start=START,end=END)
            or plan['windows']!=WINDOWS or not state.get('control_cache_reused')
            or state.get('control_evidence')!=plan['control_evidence']
            or state.get('rank_training')!=plan['rank_training']
            or state['factor_caches']['M055']['sha256']!=CONTROL_SHA
            or state['base_cache_provenance']['sha256']!=BASE_SHA
            or state['base_cache_provenance']['context']!=plan['base_cache']['context']):
        raise ValueError('Research same-input control or model lineage differs')


def accept(state_path,plan_path):
    plan=json.loads(Path(plan_path).read_text(encoding='utf-8'))
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    previous=verify_evidence(plan,folder)
    state=json.loads(Path(state_path).read_text(encoding='utf-8'))
    if state['base_cache_provenance']!=previous['base_cache_provenance']:
        raise ValueError('Reused M008 reference provenance differs from DW')
    for record in state['completed']:
        if record['experiment']=='M055':
            original=next(r for r in previous['completed'] if r['case_id']==record['case_id'])
            if (record['rows']!=original['rows'] or record['sections']!=original['sections']
                    or any(abs(record['metrics'][k]-original['metrics'][k])>1e-5 for k in METRICS)):
                raise ValueError('Strong-control metric replay differs from accepted DW research')
    return _base_accept(state_path,plan_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('state');parser.add_argument('--plan',required=True)
    args=parser.parse_args();accept(args.state,args.plan)
