"""Validate 2021 additions against native requests and preserved later models."""

import ast
import hashlib
from pathlib import Path
import sys


PREFIX_DEPENDENCY_SHA256={'run_full135_checks.py':'09eb8cc6b52f868bd6e9f4ccce32efa90792f142c23a663ccb6f81b347e5e2e3'}
_path=Path(__file__).with_name('run_full135_checks.py');_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!=PREFIX_DEPENDENCY_SHA256[_path.name]:raise ValueError('The complete native checker dependency changed')
_tree=ast.parse(_raw.decode('utf-8'))
_tree.body=[n for n in _tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_changes=0
for _n in ast.walk(_tree):
    if isinstance(_n,ast.Set) and all(isinstance(i,ast.Constant) for i in _n.elts) and {i.value for i in _n.elts}=={'M048','M049','M050','M051','M052','M053','M054','M055'}:
        _n.elts=[ast.Constant(value='M056')];_changes+=1
if _changes!=1:raise ValueError('Review the native candidate registration boundary')
ast.fix_missing_locations(_tree);exec(compile(_tree,str(_path),'exec'),globals())
REFERENCE=('2021-01-01 00:00:00','2021-12-31 23:59:59')
REQUESTS=[dict(id='BEFORE_2021_MODEL',start='2021-05-24 00:00:00',end='2021-05-28 23:59:59',prefix_end='2021-05-25 23:59:59',suffix_start='2021-05-27 10:00:00'),
    dict(id='FIRST_2021_MODEL',start='2021-06-01 00:00:00',end='2021-06-30 23:59:59',prefix_end='2021-06-10 23:59:59',suffix_start='2021-06-23 10:00:00'),
    dict(id='PRESERVED_2024_SEAM',start='2024-01-16 00:00:00',end='2024-02-14 23:59:59',prefix_end='2024-01-31 23:59:59',suffix_start='2024-02-07 10:00:00')]
CONTROLS=[dict(start='2022-02-01 00:00:00',end='2023-12-31 23:59:59',notebook_sha256='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644',factor_sha256='4a9e1b9c77571abdef960f764155048855424768f081701f2721a9f6023a2abb'),
    dict(start='2024-02-01 00:00:00',end=SCOPE[1],notebook_sha256='73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757',factor_sha256='83bddbbb59a41e0f6b204a483a563348ac014460079a31a18845982a22c808bd')]
_validate_complete=validate_plan


def validate_plan(plan):
    _validate_complete(plan)
    if plan.get('prefix_dependency_sha256')!=PREFIX_DEPENDENCY_SHA256 or plan['experiment']!='M056':raise ValueError('Register the complete prefix native checker')
    controls=plan['scope']['late_controls']
    if len(controls)!=2 or [{k:c[k] for k in expected} for c,expected in zip(controls,CONTROLS)]!=CONTROLS:
        raise ValueError('Keep both original later-model control intervals and fingerprints')


def compare_later_controls(frame,plan):
    import pandas as pd
    records=[]
    for control in plan['scope']['late_controls']:
        if sha(control['notebook'])!=control['notebook_sha256'] or sha(control['factor'])!=control['factor_sha256']:raise ValueError('The preserved control source or scored input changed')
        expected=pd.read_parquet(control['factor']);expected=expected.loc[expected.date.between(control['start'],control['end'])]
        actual=frame.loc[frame.date.between(control['start'],control['end'])]
        result=compare_frames(expected,actual,plan['absolute_tolerance'],'Preserved later-model output')
        records.append(dict(start=control['start'],end=control['end'],keys_equal=True,**result))
    return records


_run_path=Path(__file__).with_name('run_zr_refit_checks.py')
_run=next(n for n in ast.parse(_run_path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='run')
_injected=0
for _node in ast.walk(_run):
    if not hasattr(_node,'body') or not isinstance(_node.body,list):continue
    for _position,_statement in enumerate(list(_node.body)):
        if isinstance(_statement,ast.Assign) and any(ast.unparse(t)=="state['scope']" for t in _statement.targets):
            _node.body[_position+1:_position+1]=ast.parse("state['scope']['later_control_comparisons'] = compare_later_controls(frame,plan)").body;_injected+=1
if _injected!=1:raise ValueError('Review the complete native scope comparison boundary')
ast.fix_missing_locations(_run);exec(compile(ast.Module(body=[_run],type_ignores=[]),str(_run_path),'exec'),globals())


if __name__=='__main__':run(sys.argv[1])
