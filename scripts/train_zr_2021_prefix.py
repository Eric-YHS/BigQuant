"""Train three mature 2021 prefix models using the audited input catalogue."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054'
_path=Path(__file__).with_name('train_zr_full135.py');_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:raise ValueError('Complete training dependency changed')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_run=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
_changes=0
for _n in ast.walk(_run):
    if isinstance(_n,ast.For) and isinstance(_n.target,ast.Name) and _n.target.id=='year':
        if ast.literal_eval(_n.iter)!=[2024,2025,2026]:raise ValueError('Review the registered training cutoffs')
        _n.iter=ast.parse('[202105,202107,202110]',mode='eval').body;_changes+=1
    if isinstance(_n,ast.Assign) and isinstance(_n.targets[0],ast.Name) and _n.targets[0].id=='provenance':
        _n.value.keywords.append(ast.keyword(arg='feature_eligibility_audit',value=ast.parse("plan['feature_eligibility_audit']",mode='eval').body));_changes+=1
    if isinstance(_n,ast.keyword) and _n.arg=='available_from':
        _n.value=ast.parse('str(activation_for_seal(year))',mode='eval').body;_changes+=1
    if isinstance(_n,ast.Constant) and _n.value=='seal_year_February_1':
        _n.value='seal_cutoff_plus_one_month';_changes+=1
if _changes!=4:raise ValueError('Review the complete prefix training transformation')
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())
_run_fixed=run


def cutoff_for_seal(seal):
    if seal not in [202105,202107,202110]:raise ValueError('Register one audited 2021 cutoff')
    return pd.Timestamp(year=seal//100,month=seal%100,day=1)


def activation_for_seal(seal):return cutoff_for_seal(seal)+pd.DateOffset(months=1)


def mature_window(origins,endpoints,risk_dates,year,history_window):
    if history_window!='all_history':raise ValueError('Use the complete mature prefix')
    cutoff=cutoff_for_seal(year);start=pd.Timestamp('2021-01-01')
    origins=np.asarray(origins,dtype='datetime64[ns]');endpoints=np.asarray(endpoints,dtype='datetime64[ns]');risk_dates=np.asarray(risk_dates,dtype='datetime64[ns]')
    if origins.ndim!=1 or endpoints.shape!=origins.shape or risk_dates.shape!=origins.shape or any(np.isnat(a).any() for a in [origins,endpoints,risk_dates]):
        raise ValueError('The explicit dated training arrays differ')
    if not (endpoints>origins).all() or not (risk_dates<origins.astype('datetime64[D]')).all():raise ValueError('The dated labels or exposures are noncausal')
    mask=(origins>=start.to_datetime64())&(origins<cutoff.to_datetime64())&(endpoints<cutoff.to_datetime64())
    if not mask.any():raise ValueError('The mature training prefix is empty')
    return mask,start,cutoff


def run(plan_path):
    plan=json.loads(Path(plan_path).read_bytes());item=plan['feature_eligibility_audit']
    if sha(item['path'])!=item['sha256'] or plan['history_window']!='all_history':raise ValueError('Register the audited mature prefix')
    audit=json.loads(Path(item['path']).read_bytes())
    manifest=json.loads((Path(plan['cache_directory'])/'manifest.json').read_bytes())
    if audit['status']!='complete' or set(audit['scopes'])!={'2021-05-01','2021-07-01','2021-10-01'}:raise ValueError('Complete all three prefix audits')
    for cutoff,scope in audit['scopes'].items():
        if scope['latest_source_month']>=cutoff or scope['selected_feature_names']!=manifest['context']['features']:
            raise ValueError('Use only the feature catalogue observed before each cutoff')
    return _run_fixed(plan_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan');run(parser.parse_args().plan)
