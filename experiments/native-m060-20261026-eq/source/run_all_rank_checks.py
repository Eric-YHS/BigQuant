"""Run actual M060 requests, native five-year coverage, scored-input and metric checks."""
import ast
import hashlib
import json
import re
from pathlib import Path
import sys
RANK_DEPENDENCY_SHA256={'run_full135_checks.py':'09eb8cc6b52f868bd6e9f4ccce32efa90792f142c23a663ccb6f81b347e5e2e3'}
_path=Path(__file__).with_name('run_full135_checks.py');_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!=RANK_DEPENDENCY_SHA256[_path.name]:raise ValueError('Pinned complete checker differs')
_tree=ast.parse(_raw.decode('utf-8'))
_tree.body=[n for n in _tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_changes=0
for _n in ast.walk(_tree):
    if isinstance(_n,ast.Set) and all(isinstance(i,ast.Constant) for i in _n.elts) and {i.value for i in _n.elts}=={'M048','M049','M050','M051','M052','M053','M054','M055'}:
        _n.elts=[ast.Constant(value='M060')];_changes+=1
if _changes!=1:raise ValueError('Review annual rank checker registration')
ast.fix_missing_locations(_tree);exec(compile(_tree,str(_path),'exec'),globals())
REQUESTS=[dict(r) for r in REQUESTS]
REQUESTS[0]['id']='EARLY_RANK_MODEL_2023'
_validate_fixed=validate_plan

def validate_plan(plan):
    _validate_fixed(plan)
    if plan['experiment']!='M060' or plan.get('rank_dependency_sha256')!=RANK_DEPENDENCY_SHA256:
        raise ValueError('Register exact M060 native checker dependencies')
    if 'late_control' in plan['scope'] or 'late_controls' in plan['scope']:
        raise ValueError('M060 replaces late GB heads; use exact scored candidate comparison')

CAPTURE_KIND='actual_complete_native_m060_calls'
CAPTURE_COLUMNS={'base':['date','instrument','factor'],
    'components':['date','instrument','factor','c_lin','c_gb','c_clf5','c_clf12','c_clf25','c_book'],
    'factor':['date','instrument','factor']}
CAPTURE_CALLABLES={'base':'_base_main','components':'tree_components_main','factor':'main'}


def encoded(value):
    return json.dumps(value,indent=2,ensure_ascii=False).encode('utf-8')


def capture_namespace(namespace,plan,directory,records,writer=None):
    """Observe exact full-scope returns; preserve each original frame and call."""
    import pandas as pd
    directory=Path(directory)
    def write_frame(name,frame):
        directory.mkdir(parents=True,exist_ok=True)
        target=directory/(name+'.parquet');temporary=target.with_suffix('.tmp.parquet')
        frame.to_parquet(temporary,index=False);temporary.replace(target)
        return target.as_posix(),sha(target)
    writer=write_frame if writer is None else writer
    def wrap(name,original):
        def observed(datasources,first,last):
            frame=original(datasources,first,last)
            if (datasources==plan['datasources'] and pd.Timestamp(first)==pd.Timestamp(SCOPE[0])
                    and pd.Timestamp(last)==pd.Timestamp(SCOPE[1])):
                if list(frame)!=CAPTURE_COLUMNS[name] or frame.empty:
                    raise ValueError('Actual full-native capture schema or values are unavailable: '+name)
                path,digest=writer(name,frame)
                records[name]=dict(file=path,sha256=digest,rows=len(frame),sections=int(frame.date.nunique()),
                    output_columns=list(frame),first_date=str(frame.date.min()),last_date=str(frame.date.max()),
                    source_callable=CAPTURE_CALLABLES[name],call_start=SCOPE[0],call_end=SCOPE[1])
            return frame
        return observed
    for name,callable_name in CAPTURE_CALLABLES.items():
        namespace[callable_name]=wrap(name,namespace[callable_name])
    return namespace


def validate_capture(state,plan,notebook_source_sha256=None):
    """Validate the embedded aggregate proof without reading cloud factor rows."""
    item=state['native_capture'];manifest=item['manifest']
    core={k:v for k,v in state.items() if k!='native_capture'}
    if (state['status']!='complete' or manifest['capture_kind']!=CAPTURE_KIND
            or manifest['plan_id']!=plan['plan_id'] or manifest['plan_sha256']!=state['plan_sha256']
            or manifest['script_sha256']!=plan['script_sha256']
            or manifest['notebook_sha256']!=plan['notebook_sha256']
            or manifest['datasources']!=plan['datasources']
            or manifest['scope']!=dict(start=SCOPE[0],end=SCOPE[1])
            or manifest['native_state_hash_role']!='complete_validation_state_before_capture_link'
            or manifest['native_validation_state_sha256']!=hashlib.sha256(encoded(core)).hexdigest()
            or item['manifest_sha256']!=hashlib.sha256(encoded(manifest)).hexdigest()
            or set(manifest['files'])!=set(CAPTURE_COLUMNS)):
        raise ValueError('Actual full-native capture provenance differs from completed EQ validation')
    if not re.fullmatch('[0-9a-f]{64}',manifest['notebook_source_sha256']):
        raise ValueError('Actual complete Notebook source fingerprint is missing')
    if notebook_source_sha256 is not None and manifest['notebook_source_sha256']!=notebook_source_sha256:
        raise ValueError('Actual captured call source differs from selected Notebook code')
    directory=Path('.native-m060-capture')/plan['plan_id']
    if item['manifest_file']!=(directory/'manifest.json').as_posix():
        raise ValueError('Register the dedicated actual native capture manifest')
    for name,record in manifest['files'].items():
        if (record['file']!=(directory/(name+'.parquet')).as_posix()
                or not re.fullmatch('[0-9a-f]{64}',record['sha256'])
                or record['source_callable']!=CAPTURE_CALLABLES[name]
                or record['call_start']!=SCOPE[0] or record['call_end']!=SCOPE[1]
                or record['output_columns']!=CAPTURE_COLUMNS[name]
                or any(not isinstance(record[k],int) or isinstance(record[k],bool) or record[k]<=0 for k in ['rows','sections'])
                or record['rows']<record['sections']):
            raise ValueError('Actual native capture file/schema/count proof differs: '+name)
        first,last=map(datetime.fromisoformat,[record['first_date'],record['last_date']])
        if not datetime.fromisoformat(SCOPE[0])<=first<=last<=datetime.fromisoformat(SCOPE[1]):
            raise ValueError('Actual capture timestamps exceed native scope')
    if (manifest['files']['base']['sections']!=19376
            or any(manifest['files']['factor'][k]!=state['scope'][k] for k in ['rows','sections'])
            or manifest['files']['factor']['sections']!=19376
            or datetime.fromisoformat(manifest['files']['components']['first_date'])<datetime(2022,2,1)):
        raise ValueError('Actual complete native capture coverage differs')
    return manifest


_run_complete=run
_load_entry_complete=load_entry


def run(plan_path):
    """Retain every native gate and append capture evidence only after completion."""
    global load_entry
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_bytes())
    directory=Path('.native-m060-capture')/plan['plan_id']
    records={}
    def observed_loader(path):
        namespace,digest=_load_entry_complete(path)
        return capture_namespace(namespace,plan,directory,records),digest
    load_entry=observed_loader
    try:
        _run_complete(plan_path)
    finally:
        load_entry=_load_entry_complete
    state_path=Path(plan['plan_id']+'.state.json');state=json.loads(state_path.read_bytes())
    if 'native_capture' in state:
        validate_capture(state,plan)
        return
    if state['status']!='complete' or set(records)!=set(CAPTURE_COLUMNS):
        raise ValueError('Complete actual native computation and all three captured return frames')
    notebook=json.loads(Path(plan['notebook']).read_bytes())
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    manifest=dict(capture_kind=CAPTURE_KIND,plan_id=plan['plan_id'],plan_sha256=sha(plan_path),
        script_sha256=plan['script_sha256'],notebook_sha256=plan['notebook_sha256'],
        notebook_source_sha256=hashlib.sha256(code.encode('utf-8')).hexdigest(),
        datasources=plan['datasources'],scope=dict(start=SCOPE[0],end=SCOPE[1]),
        native_state_hash_role='complete_validation_state_before_capture_link',
        native_validation_state_sha256=hashlib.sha256(encoded(state)).hexdigest(),files=records)
    state['native_capture']=dict(manifest_file=(directory/'manifest.json').as_posix(),
        manifest_sha256=hashlib.sha256(encoded(manifest)).hexdigest(),manifest=manifest)
    validate_capture(state,plan,hashlib.sha256(code.encode('utf-8')).hexdigest())
    save(directory/'manifest.json',manifest)
    save(state_path,state)


if __name__=='__main__':run(sys.argv[1])
