"""Train full135 heads for 2022 and 2023 using only their mature prefixes."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054'
_path=Path(__file__).with_name('train_zr_full135.py');_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The mature full135 training dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_run=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
_changes=0
for _node in ast.walk(_run):
    if isinstance(_node,ast.For) and isinstance(_node.target,ast.Name) and _node.target.id=='year':
        if ast.literal_eval(_node.iter)!=[2024,2025,2026]:raise ValueError('Review the fixed annual training boundary')
        _node.iter=ast.parse('[2022,2023]',mode='eval').body;_changes+=1
    elif isinstance(_node,ast.Assign) and isinstance(_node.targets[0],ast.Name) and _node.targets[0].id=='provenance':
        _node.value.keywords.append(ast.keyword(arg='feature_eligibility_audit',value=ast.parse("plan['feature_eligibility_audit']",mode='eval').body))
        _changes+=1
if _changes!=2:raise ValueError('Review the early annual training transformations')
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())
_run_fixed=run


def run(plan_path):
    plan=json.loads(Path(plan_path).read_text(encoding='utf-8'))
    item=plan['feature_eligibility_audit']
    if sha(item['path'])!=item['sha256'] or plan['history_window']!='all_history':
        raise ValueError('Register the causal early-year eligibility audit and complete history')
    audit=json.loads(Path(item['path']).read_text(encoding='utf-8'))
    if audit['status']!='complete' or set(audit['scopes'])!={'2022','2023'}:
        raise ValueError('Complete both early-year feature eligibility prefixes')
    manifest=json.loads((Path(plan['cache_directory'])/'manifest.json').read_text(encoding='utf-8'))
    for year in ['2022','2023']:
        scope=audit['scopes'][year]
        if (scope['latest_source_month']>=year+'-01-01' or scope['selected_feature_names']!=manifest['context']['features']
                or not scope['selected_order_matches_actual'] or scope['present_rows']<=0):
            raise ValueError('Early features require availability statistics strictly before each seal')
    return _run_fixed(plan_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
