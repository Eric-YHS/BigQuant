"""M060 exact control reuse, actual research execution and complete native gates."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_all_rank_research as research
import run_all_rank_checks as checks
import import_all_rank_research as importer
import prepare_all_rank_submission as prepare
import make_all_rank_delivery_plans as plans


def dk_fixture(tmp_path):
    old = ROOT/'experiments/full135-research-m048-20261026-dk'
    paths = dict(plan=ROOT/'configs/full135_research_m048_plan.json', state=old/'state.json', results=old/'results.json')
    plan = json.loads(paths['plan'].read_bytes())
    plan.update(candidate='M060', control_factor=dict(file='control.parquet', sha256=research.CONTROL_SHA),
        control_evidence={key: dict(file='dk_'+key+'.json', sha256=value) for key,value in research.DK_HASHES.items()})
    for key,path in paths.items(): shutil.copyfile(path, tmp_path/('dk_'+key+'.json'))
    return plan


def test_exact_accepted_control_lineage_is_required(tmp_path):
    plan = dk_fixture(tmp_path)
    assert research.control_evidence(plan,tmp_path)['status']=='complete'
    for key in ['base_cache','control_factor','control_notebook']:
        changed=deepcopy(plan); changed[key]['sha256']='0'*64
        with pytest.raises(ValueError): research.control_evidence(changed,tmp_path)
    (tmp_path/'dk_state.json').write_text('{}')
    with pytest.raises(ValueError,match='DK evidence'): research.control_evidence(plan,tmp_path)


def native_plan():
    plan=json.loads((ROOT/'configs/full135_native_m055_dx_plan.json').read_bytes())
    plan.update(experiment='M060',rank_dependency_sha256=checks.RANK_DEPENDENCY_SHA256,requests=deepcopy(checks.REQUESTS))
    plan['scope'].pop('late_control')
    plan['scope']['comparison_components'].update(start=checks.REFERENCE[0],end=checks.REFERENCE[1])
    plan['scope']['evaluations'][0].update(case_id='M060-PRIMARY24_25',start=checks.REFERENCE[0],end=checks.REFERENCE[1])
    return plan


def test_native_keeps_full_scope_all_requests_and_exact_scored_replay():
    plan=native_plan();checks.validate_plan(plan)
    for kind in ['scope','request','metrics','dependency','late','candidate']:
        changed=deepcopy(plan)
        if kind=='scope':changed['scope']['start']='2022-01-01 00:00:00'
        elif kind=='request':changed['requests'].pop()
        elif kind=='metrics':changed['scope']['evaluations'][0]['expected_metrics'].pop('turnover')
        elif kind=='dependency':changed['rank_dependency_sha256']={}
        elif kind=='late':changed['scope']['late_control']={}
        else:changed['experiment']='M059'
        with pytest.raises(ValueError):checks.validate_plan(changed)
    with pytest.raises(ValueError,match='registered execution'):
        prepare.verify_native(dict(status='running'),plan,ROOT/'AGENTS.md',{},'M060')


@pytest.mark.parametrize('key,value',[('keys_equal',False),('rows',99),('max_absolute_difference',float('nan')),('max_absolute_difference',1e-6)])
def test_preparer_rejects_changed_scored_values(key,value):
    spec=dict(start='2024-01-01',end='2025-12-30')
    actual=dict(spec,keys_equal=True,rows=100,max_absolute_difference=0.)
    actual[key]=value
    with pytest.raises(ValueError):prepare.verify_comparison(actual,spec,100,1e-7)


def test_research_calls_actual_candidate_once_and_reuses_exact_control(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    plan=dk_fixture(tmp_path);plan['plan_id']='synthetic-m060'
    plan['candidate_notebook']=dict(file='M060.ipynb',sha256='1'*64)
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2024-03-01 10:00','2024-09-02 10:00','2025-03-03 10:00','2025-09-01 10:00']),instrument='synthetic',factor=[.1,.2,.3,.4]))
    frame.to_parquet('base.parquet',index=False);frame.to_parquet('control.parquet',index=False)
    plan['base_cache']=dict(file='base.parquet',sha256=research.sha('base.parquet'))
    actual_control_sha=research.sha('control.parquet')
    metrics=dict(ic_mean=.03,ic_ir=.6,sharpe_ratio=20.,turnover=.7,max_drawdown=.1)
    old=dict(completed=[dict(case_id='M036-'+window['id'],metrics=metrics) for window in research.WINDOWS])
    monkeypatch.setattr(research,'validate_plan',lambda _:None)
    monkeypatch.setattr(research,'control_evidence',lambda *args:old)
    calls=[];namespace={}
    def main(mapping,first,last):
        calls.append((first,last))
        return namespace['_base_main'](mapping,first,last).assign(factor=lambda value:value.factor+1)
    namespace.update(main=main,validate_factor=lambda *args:None)
    def load(path):
        if path.name=='M060.ipynb':return namespace,'1'*64
        return dict(blend_components=lambda *args:pytest.fail('Original control must be reused')), '2'*64
    monkeypatch.setattr(research,'load_entry',load)
    monkeypatch.setitem(sys.modules,'dai',SimpleNamespace(query=lambda *args,**kwargs:SimpleNamespace(df=lambda:frame[['date','instrument']].copy())))
    evaluations=[]
    def evaluate(factor_data,show):
        evaluations.append(len(factor_data));print(' '.join(k+'='+str(v) for k,v in metrics.items()))
    monkeypatch.setitem(sys.modules,'bigmodule',SimpleNamespace(M=SimpleNamespace(gifp_eval=SimpleNamespace(v1=evaluate))))
    monkeypatch.setitem(sys.modules,'resource',SimpleNamespace(RUSAGE_SELF=0,getrusage=lambda _:SimpleNamespace(ru_maxrss=1024)))
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan));research.run(path)
    state=json.loads((tmp_path/'synthetic-m060.state.json').read_bytes())
    assert state['status']=='complete' and len(calls)==1 and len(evaluations)==10
    assert state['factor_caches']['M036']['sha256']==actual_control_sha
    assert state['factor_caches']['M036']['file']=='control.parquet'
    assert not Path('synthetic-m060-M036-factor.parquet').exists()
    assert len(state['completed'])==10


def test_freezing_requires_identical_existing_bytes(tmp_path):
    path=tmp_path/'source.py';plans.freeze(path,b'one');plans.freeze(path,b'one')
    with pytest.raises(ValueError,match='Frozen'):plans.freeze(path,b'two')


def test_transparent_capture_returns_same_frames_and_ignores_every_short_request(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    plan=native_plan();plan['plan_id']='synthetic-eq'
    date=pd.to_datetime(['2024-02-01 10:00','2024-02-01 10:15'])
    frames={name:pd.DataFrame({column:date if column=='date' else ['synthetic']*2 if column=='instrument' else [.1,.2]
        for column in columns}) for name,columns in checks.CAPTURE_COLUMNS.items()}
    originals={name:frame.copy(deep=True) for name,frame in frames.items()}
    namespace={}
    namespace['_base_main']=lambda *args:frames['base']
    namespace['tree_components_main']=lambda *args:frames['components']
    def native_main(mapping,first,last):
        assert namespace['_base_main'](mapping,first,last) is frames['base']
        assert namespace['tree_components_main'](mapping,first,last) is frames['components']
        return frames['factor']
    namespace['main']=native_main
    records={};directory=Path('.native-m060-capture')/plan['plan_id']
    checks.capture_namespace(namespace,plan,directory,records)
    for request in checks.REQUESTS:
        assert namespace['main'](plan['datasources'],request['start'],request['end']) is frames['factor']
    assert records=={} and not directory.exists()
    assert namespace['main'](plan['datasources'],checks.SCOPE[0],checks.SCOPE[1]) is frames['factor']
    assert set(records)=={'base','components','factor'}
    for name,record in records.items():
        pd.testing.assert_frame_equal(frames[name],originals[name])
        pd.testing.assert_frame_equal(pd.read_parquet(record['file']),originals[name])
        assert record['sha256']==checks.sha(record['file'])
        assert record['source_callable']==checks.CAPTURE_CALLABLES[name]
        assert record['rows']==2 and record['sections']==2
        assert all(not isinstance(value,pd.DataFrame) for value in record.values())


def capture_fixture():
    import hashlib
    plan=native_plan();plan['plan_id']='native-m060-20261026-eq'
    state=dict(status='complete',plan_sha256='a'*64,scope=dict(rows=5807304,sections=19376))
    directory=Path('.native-m060-capture')/plan['plan_id']
    files={}
    for name in checks.CAPTURE_COLUMNS:
        files[name]=dict(file=(directory/(name+'.parquet')).as_posix(),sha256='b'*64,
            rows=5807304 if name!='components' else 4539000,sections=19376 if name!='components' else 15184,
            output_columns=checks.CAPTURE_COLUMNS[name],first_date='2022-02-07 09:45:00' if name=='components' else '2021-01-04 09:45:00',
            last_date='2025-12-30 15:00:00',source_callable=checks.CAPTURE_CALLABLES[name],call_start=checks.SCOPE[0],call_end=checks.SCOPE[1])
    manifest=dict(capture_kind=checks.CAPTURE_KIND,plan_id=plan['plan_id'],plan_sha256=state['plan_sha256'],
        script_sha256=plan['script_sha256'],notebook_sha256=plan['notebook_sha256'],notebook_source_sha256='c'*64,
        datasources=plan['datasources'],scope=dict(start=checks.SCOPE[0],end=checks.SCOPE[1]),
        native_state_hash_role='complete_validation_state_before_capture_link',
        native_validation_state_sha256=hashlib.sha256(checks.encoded(state)).hexdigest(),files=files)
    state['native_capture']=dict(manifest_file=(directory/'manifest.json').as_posix(),
        manifest_sha256=hashlib.sha256(checks.encoded(manifest)).hexdigest(),manifest=manifest)
    return plan,state


def test_capture_proof_binds_complete_native_state_source_and_file_metadata():
    import hashlib
    plan,state=capture_fixture()
    assert checks.validate_capture(state,plan,'c'*64)['files']['factor']['sections']==19376
    for kind in ['native_state','source','manifest','files','factor_count','component_dates']:
        changed=deepcopy(state)
        if kind=='native_state':changed['scope']['rows']-=1
        elif kind=='source':changed['native_capture']['manifest']['notebook_source_sha256']='d'*64
        elif kind=='manifest':changed['native_capture']['manifest_sha256']='d'*64
        elif kind=='files':changed['native_capture']['manifest']['files'].pop('base')
        elif kind=='factor_count':changed['native_capture']['manifest']['files']['factor']['rows']-=1
        else:changed['native_capture']['manifest']['files']['components']['first_date']='2021-12-01 09:45:00'
        if kind in ['source','factor_count','component_dates']:
            changed['native_capture']['manifest_sha256']=hashlib.sha256(checks.encoded(changed['native_capture']['manifest'])).hexdigest()
        with pytest.raises(ValueError):checks.validate_capture(changed,plan,'c'*64)
