"""Freeze M046 with the original native gates and complete CH control evidence."""

import ast
import hashlib
from pathlib import Path

DEPENDENCY_SHA256={'prepare_zr_refit_submission.py':'841207f094f4f61b718766f8ec5461ea85adc0b6b32b1f67267592c1dfcd7ee6'}
_path=Path(__file__).with_name('prepare_zr_refit_submission.py')
_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!=DEPENDENCY_SHA256[_path.name]:
    raise ValueError('Frozen submission-preparation dependency changed')
_tree=ast.parse(_raw.decode('utf-8'))
_guards=[node for node in _tree.body if isinstance(node,ast.If) and isinstance(node.test,ast.Compare)
         and isinstance(node.test.left,ast.Name) and node.test.left.id=='__name__']
if len(_guards)!=1:
    raise ValueError('Review preparation CLI boundary')
_tree.body.remove(_guards[0])
_imports=0
_algorithms=0
_gate=0
_evidence=0
_manifest=0
for _node in ast.walk(_tree):
    if isinstance(_node,ast.ImportFrom):
        if _node.module=='import_zr_refit_research':
            _node.module='import_zr_extra_research';_imports+=1
        elif _node.module=='run_zr_refit_checks':
            _node.module='run_zr_extra_checks';_imports+=1
    if isinstance(_node,ast.Constant) and _node.value=='run_zr_refit_checks.py':
        _node.value='run_zr_extra_checks.py'
    if isinstance(_node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ALGORITHMS' for t in _node.targets):
        _node.value=ast.parse("{'M046':'extra_trees'}",mode='eval').body;_algorithms+=1
    if isinstance(_node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='manifest' for t in _node.targets):
        _node.value.keywords.extend(ast.parse("dict(control_reference=dict(research['control_reference'], results_sha256=research['control_results_sha256']), control_metrics={case['case_id']:case['metrics'] for case in research['control_completed']})",mode='eval').body.keywords)
        _manifest+=1
    if isinstance(_node,ast.If) and any(isinstance(n,ast.Constant) and n.value=='Complete the fixed six-candidate primary and four-half research comparison' for n in ast.walk(_node)):
        for _compare in ast.walk(_node.test):
            if isinstance(_compare,ast.Constant) and type(_compare.value) is int:
                if _compare.value==6:_compare.value=1
                elif _compare.value==30:_compare.value=5
        _gate+=1
_prepare=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare')
for _index,_node in enumerate(_prepare.body):
    if (isinstance(_node,ast.Expr) and isinstance(_node.value,ast.Call)
            and isinstance(_node.value.func,ast.Attribute) and isinstance(_node.value.func.value,ast.Name)
            and _node.value.func.value.id=='evidence_paths' and _node.value.func.attr=='update'):
        _prepare.body[_index+1:_index+1]=ast.parse("evidence_paths.update(control_plan=ROOT/'configs/zr_refit_research_plan.json', controls=ROOT/'experiments'/research_plan['plan_id']/'control_evidence'/(research['control_reference']['plan_id']+'-results.json'))").body
        _evidence+=1
        break
if (_imports,_algorithms,_gate,_evidence,_manifest)!=(2,1,1,1,1):
    raise ValueError('Review controlled M046 preparation adaptation')
ast.fix_missing_locations(_tree)
DERIVED_AST_SHA256=hashlib.sha256(ast.dump(_tree,include_attributes=False).encode()).hexdigest()
exec(compile(_tree,str(_path),'exec'),globals())
_verify_market_research=verify_research
_verify_refit_native=verify_native


def verify_research(research,plan,plan_path,root=None):
    root=ROOT if root is None else Path(root)
    checked=_verify_market_research(research,plan,plan_path,root=root)
    if checked['status']!='complete' or checked['controls_pending'] or len(checked['control_completed'])!=15:
        raise ValueError('Complete M046 and all thirty CH control cases before preparing a submission')
    snapshot=root/'experiments'/plan['plan_id']/'control_evidence'/(checked['control_reference']['plan_id']+'-results.json')
    if not snapshot.is_file() or sha(snapshot)!=checked['control_results_sha256']:
        raise ValueError('Accepted completed CH control snapshot is missing or changed')
    return checked


def verify_native(native,plan,plan_path,candidate,fingerprint,primary,research):
    from run_zr_extra_checks import DEPENDENCY_SHA256 as dependencies
    for name,digest in dependencies.items():
        if sha(ROOT/'experiments'/plan['plan_id']/'source'/name)!=digest:
            raise ValueError('Frozen M046 native-check dependency changed')
    return _verify_refit_native(native,plan,plan_path,candidate,fingerprint,primary,research)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',default='M046',choices=['M046'])
    parser.add_argument('--research-plan',required=True)
    parser.add_argument('--checks-plan',required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    prepare(args.candidate,args.research_plan,args.checks_plan,args.check_only)
