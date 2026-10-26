"""Accept 2022/2023 models and independently reconstruct prefix eligibility."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='87963bba6fe7a6487f6de597327fb3d00aaca6eea671db55d08936dd3b12e1b2'
_path=Path(__file__).with_name('import_zr_full135.py');_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:raise ValueError('The complete model acceptance dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_changes=dict(seals=0,plan=0,provenance=0,trainer=0)
for _node in ast.walk(_tree):
    if isinstance(_node,ast.List) and all(isinstance(i,ast.Constant) for i in _node.elts):
        if [i.value for i in _node.elts]==[2024,2025,2026]:
            _node.elts=[ast.Constant(value=2022),ast.Constant(value=2023)];_changes['seals']+=1
    elif isinstance(_node,ast.Constant) and _node.value=='scripts/train_zr_full135.py':
        _node.value='scripts/train_zr_early_seals.py';_changes['trainer']+=1
_verify=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_provenance')
for _node in ast.walk(_verify):
    if isinstance(_node,ast.Assign) and isinstance(_node.targets[0],ast.Name):
        if _node.targets[0].id=='expected_fields':
            _node.value.elts.append(ast.Constant(value='feature_eligibility_audit'));_changes['plan']+=1
        elif _node.targets[0].id=='expected':
            _node.value.keywords.append(ast.keyword(arg='feature_eligibility_audit',value=ast.parse("plan['feature_eligibility_audit']",mode='eval').body))
            _changes['provenance']+=1
if _changes!=dict(seals=2,plan=1,provenance=1,trainer=1):raise ValueError('Review the early-seal acceptance boundary')
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())
_verify_fixed=verify_provenance


def verify_provenance(model,plan,plan_path):
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    item=plan['feature_eligibility_audit']
    if sha(folder/item['path'])!=item['sha256']:raise ValueError('The early eligibility audit differs')
    audit=json.loads((folder/item['path']).read_text(encoding='utf-8'))
    original=ROOT/'experiments'/audit['source']['file']
    if sha(original)!=audit['source']['sha256'] or sha(folder/'early_seal_source_availability.json')!=audit['source']['sha256']:
        raise ValueError('The original observed monthly availability evidence differs')
    evidence=json.loads(original.read_text(encoding='utf-8'))
    for year in [2022,2023]:
        months=[m for m in evidence['months'] if timestamp(m['start'])<pd.Timestamp(year=year,month=1,day=1)]
        if len(months)!=12*(year-2021):raise ValueError('Complete the early prefix availability months')
        total=sum(m['present_rows'] for m in months);names=months[0]['feature_names']
        counts={k:sum(m['finite_counts'][k] for m in months) for k in names}
        expected=dict(months=len(months),latest_source_month=months[-1]['start'],present_rows=total,
            finite_counts=counts,finite_rates={k:v/total for k,v in counts.items()},
            selected_feature_names=[k for k in names if counts[k]/total>.9],selected_order_matches_actual=True)
        if audit['scopes'][str(year)]!=expected or expected['selected_feature_names']!=model['features']:
            raise ValueError('The selected early feature catalogue used a different history prefix')
    for path in [ROOT/'scripts/train_zr_full135.py',folder/'train_zr_full135.py']:
        if sha(path)!='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054':
            raise ValueError('The complete mature training dependency differs')
    return _verify_fixed(model,plan,plan_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();import_parameters(args.parameters,args.plan)
