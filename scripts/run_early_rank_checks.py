"""Validate early ranking models, five-year coverage and unchanged late output."""

import ast
import hashlib
from pathlib import Path
import sys


RANK_DEPENDENCY_SHA256={'run_full135_checks.py':'09eb8cc6b52f868bd6e9f4ccce32efa90792f142c23a663ccb6f81b347e5e2e3'}
_early_base_path=Path(__file__).with_name('run_full135_checks.py')
_early_base_bytes=_early_base_path.read_bytes()
if hashlib.sha256(_early_base_bytes).hexdigest()!=RANK_DEPENDENCY_SHA256[_early_base_path.name]:
    raise ValueError('The complete native-check dependency differs')
_early_tree=ast.parse(_early_base_bytes.decode('utf-8'))
_early_tree.body=[n for n in _early_tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_candidate_changes=0
for _node in ast.walk(_early_tree):
    if isinstance(_node,ast.Set) and all(isinstance(i,ast.Constant) for i in _node.elts) and {i.value for i in _node.elts}=={'M048','M049','M050','M051','M052','M053','M054','M055'}:
        _node.elts=[ast.Constant(value='M059')];_candidate_changes+=1
if _candidate_changes!=1:raise ValueError('Review the complete rank candidate whitelist')
ast.fix_missing_locations(_early_tree)
exec(compile(_early_tree,str(_early_base_path),'exec'),globals())
REFERENCE=('2022-01-01 00:00:00','2023-12-31 23:59:59')
REQUESTS=[
    dict(id='PRE_MODEL_2021',start='2021-01-04 00:00:00',end='2021-01-08 23:59:59',
        prefix_end='2021-01-05 23:59:59',suffix_start='2021-01-07 10:00:00'),
    dict(id='FIRST_EARLY_MODEL_2022',start='2022-02-01 00:00:00',end='2022-02-28 23:59:59',
        prefix_end='2022-02-10 23:59:59',suffix_start='2022-02-23 10:00:00'),
    dict(id='EARLY_TO_ORIGINAL_2024',start='2024-01-16 00:00:00',end='2024-02-14 23:59:59',
        prefix_end='2024-01-31 23:59:59',suffix_start='2024-02-07 10:00:00')]
_validate_complete=validate_plan


def validate_plan(plan):
    if plan.get('rank_dependency_sha256')!=RANK_DEPENDENCY_SHA256 or plan.get('experiment')!='M059':
        raise ValueError('Register the exact expanded-model checker and candidate')
    _validate_complete(plan)
    late=plan['scope']['late_control']
    if ((late['start'],late['end'])!=('2024-02-01 00:00:00',SCOPE[1])
            or late['notebook_sha256']!='73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757'
            or late['factor_sha256']!='83bddbbb59a41e0f6b204a483a563348ac014460079a31a18845982a22c808bd'):
        raise ValueError('Register the complete unchanged original M036 late interval')


def compare_late_control(frame,plan):
    import pandas as pd
    if frame.date.nunique()!=19376:raise ValueError('Complete all 19376 native five-year sections')
    item=plan['scope']['late_control']
    if sha(item['notebook'])!=item['notebook_sha256'] or sha(item['factor'])!=item['factor_sha256']:
        raise ValueError('The original M036 late control source or scored rows changed')
    reference=pd.read_parquet(item['factor'])
    reference=reference.loc[reference.date.between(item['start'],item['end'])]
    actual=frame.loc[frame.date.between(item['start'],item['end'])]
    result=compare_frames(reference,actual,plan['absolute_tolerance'],'Unchanged M036 late output')
    return dict(start=item['start'],end=item['end'],keys_equal=True,**result)


# Keep the complete original execution flow and add one independent late comparison.
_original_run_path=Path(__file__).with_name('run_zr_refit_checks.py')
_run_function=next(n for n in ast.parse(_original_run_path.read_text(encoding='utf-8')).body
    if isinstance(n,ast.FunctionDef) and n.name=='run')
_injections=0
for _node in ast.walk(_run_function):
    if not hasattr(_node,'body') or not isinstance(_node.body,list):continue
    for _position,_statement in enumerate(list(_node.body)):
        if isinstance(_statement,ast.Assign) and any(ast.unparse(t)=="state['scope']" for t in _statement.targets):
            _node.body[_position+1:_position+1]=ast.parse("state['scope']['late_control_comparison'] = compare_late_control(frame,plan)").body
            _injections+=1
if _injections!=1:raise ValueError('Review the complete native scope comparison boundary')
ast.fix_missing_locations(_run_function)
exec(compile(ast.Module(body=[_run_function],type_ignores=[]),str(_original_run_path),'exec'),globals())


if __name__=='__main__':run(sys.argv[1])
