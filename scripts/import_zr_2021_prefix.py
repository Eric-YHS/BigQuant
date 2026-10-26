"""Accept three 2021 models with original training gates and independent prefix audits."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='87963bba6fe7a6487f6de597327fb3d00aaca6eea671db55d08936dd3b12e1b2'
_path=Path(__file__).with_name('import_zr_full135.py');_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!=DEPENDENCY_SHA256:raise ValueError('Complete model acceptance changed')
_tree=ast.parse(_raw.decode('utf-8'))
_tree.body=[n for n in _tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_changes=dict(seals=0,trainer=0,provenance=0,plan=0,activation=0,dates=0)
for _n in ast.walk(_tree):
    if isinstance(_n,ast.List) and all(isinstance(i,ast.Constant) for i in _n.elts) and [i.value for i in _n.elts]==[2024,2025,2026]:
        _n.elts=[ast.Constant(value=i) for i in [202105,202107,202110]];_changes['seals']+=1
    elif isinstance(_n,ast.Constant) and _n.value=='scripts/train_zr_full135.py':
        _n.value='scripts/train_zr_2021_prefix.py';_changes['trainer']+=1
    elif isinstance(_n,ast.Constant) and _n.value=='seal_year_February_1':
        _n.value='seal_cutoff_plus_one_month';_changes['activation']+=1
    if isinstance(_n,ast.Call) and ast.unparse(_n.func)=='pd.Timestamp' and any(k.arg=='year' and isinstance(k.value,ast.Name) and k.value.id=='year' for k in _n.keywords):
        month=next(k.value.value for k in _n.keywords if k.arg=='month')
        _n.func=ast.Name(id='cutoff_for_seal' if month==1 else 'activation_for_seal',ctx=ast.Load());_n.args=[ast.Name(id='year',ctx=ast.Load())];_n.keywords=[];_changes['dates']+=1
_verify=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_provenance')
for _n in ast.walk(_verify):
    if isinstance(_n,ast.Assign) and isinstance(_n.targets[0],ast.Name):
        if _n.targets[0].id=='expected_fields':_n.value.elts.append(ast.Constant(value='feature_eligibility_audit'));_changes['plan']+=1
        elif _n.targets[0].id=='expected':_n.value.keywords.append(ast.keyword(arg='feature_eligibility_audit',value=ast.parse("plan['feature_eligibility_audit']",mode='eval').body));_changes['provenance']+=1
if _changes!=dict(seals=2,trainer=1,provenance=1,plan=1,activation=1,dates=2):raise ValueError('Review prefix acceptance transformations: '+repr(_changes))
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())
_verify_fixed=verify_provenance
from train_zr_2021_prefix import cutoff_for_seal,activation_for_seal


def verify_provenance(model,plan,plan_path):
    folder=ROOT/'experiments'/plan['plan_id']/'source';item=plan['feature_eligibility_audit']
    if sha(folder/item['path'])!=item['sha256']:raise ValueError('The prefix audit source differs')
    audit=json.loads((folder/item['path']).read_bytes());source=ROOT/'experiments'/audit['source']['file']
    if sha(source)!=audit['source']['sha256'] or sha(folder/'prefix_source_availability.json')!=audit['source']['sha256']:raise ValueError('Original availability evidence differs')
    raw=json.loads(source.read_bytes())
    for cutoff,scope in audit['scopes'].items():
        months=[m for m in raw['months'] if m['start'][:10]<cutoff];total=sum(m['present_rows'] for m in months)
        counts={k:sum(m['finite_counts'][k] for m in months) for k in months[0]['feature_names']}
        expected=dict(months=len(months),latest_source_month=months[-1]['start'],present_rows=total,finite_counts=counts,
            selected_feature_names=[k for k in months[0]['feature_names'] if counts[k]/total>.9])
        if expected!=scope or scope['selected_feature_names']!=model['features']:raise ValueError('The feature eligibility used a different historical prefix')
    for p in [ROOT/'scripts/train_zr_full135.py',folder/'train_zr_full135.py']:
        if sha(p)!='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054':raise ValueError('The full causal trainer dependency differs')
    return _verify_fixed(model,plan,plan_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    a=parser.parse_args();import_parameters(a.parameters,a.plan)
