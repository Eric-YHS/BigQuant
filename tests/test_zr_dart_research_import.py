"""Market results remain pending until the independently verified CH controls finish."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def importer(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('extra_research_tested',ROOT/'scripts/import_zr_dart_research.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_completed_own_model_is_pending_until_all_controls_finish(importer,monkeypatch):
    own=dict(plan_id='market',status='complete',completed=[dict(case_id='M047-PRIMARY24_25')])
    monkeypatch.setattr(importer,'_verify_own_state',lambda *args,**kwargs:deepcopy(own))
    monkeypatch.setattr(importer,'verify_controls',lambda *args:None)
    reference=dict(plan_id='zr-refit-models-20261025-ch',plan_sha256='a'*64,candidates=['M041','M008','M036'])
    result=importer.verify_state(own,dict(control_reference=reference),'unused')
    assert result['status']=='running' and result['own_status']=='complete'
    assert result['controls_pending'] is True and result['control_completed']==[]
    controls=[dict(case_id='control-'+str(i)) for i in range(15)]
    monkeypatch.setattr(importer,'verify_controls',lambda *args:dict(results_sha256='b'*64,completed=controls))
    final=importer.verify_state(result,dict(control_reference=reference),'unused')
    assert final['status']=='complete' and not final['controls_pending']
    assert final['control_completed']==controls and final['control_results_sha256']=='b'*64


def test_existing_control_metrics_cannot_be_changed(importer,monkeypatch):
    own=dict(status='complete',completed=[])
    monkeypatch.setattr(importer,'_verify_own_state',lambda *args,**kwargs:dict(own))
    monkeypatch.setattr(importer,'verify_controls',lambda *args:dict(results_sha256='a'*64,completed=[dict(case_id='actual')]))
    with pytest.raises(ValueError,match='control evidence differs'):
        importer.verify_state(dict(own,control_completed=[dict(case_id='forged')]),dict(control_reference={}),None)


def control_fixture(importer,tmp_path,monkeypatch,status='complete'):
    monkeypatch.setattr(importer,'ROOT',tmp_path)
    windows=[dict(id=name,start='2024-01-01',end='2025-12-30',role='previously_observed_research_period')
             for name in ['PRIMARY24_25','H2024_1','H2024_2','H2025_1','H2025_2']]
    notebooks={identity:dict(sha256=identity*8) for identity in ['M008','M036']}
    plan=dict(plan_id='market-test',control_reference=dict(plan_id='zr-refit-models-20261025-ch',
        plan_sha256='',candidates=['M041','M008','M036']),windows=windows,
        calculation_window=dict(start='2024-01-01',end='2025-12-30'),notebooks=notebooks,
        baseline_cache=dict(sha256='a'*64),full_cache=dict(sha256='b'*64))
    control=dict(plan_id=plan['control_reference']['plan_id'],windows=windows,notebooks=notebooks,
        calculation_window=plan['calculation_window'],baseline_cache=plan['baseline_cache'],full_cache=plan['full_cache'],
        candidates=['M008','M036','M041','M042','M043','M044'])
    from test_zr_refit_research_import import write
    path=write(tmp_path/'configs/zr_refit_research_plan.json',control)
    plan['control_reference']['plan_sha256']=importer.sha(path)
    write(tmp_path/'experiments/market-test/source'/path.name,control)
    completed=[dict(case_id=identity+'-'+window['id'],experiment=identity)
               for identity in control['candidates'] for window in windows]
    result=dict(status=status,completed=completed if status=='complete' else completed[:5])
    file=write(tmp_path/'experiments'/control['plan_id']/'results.json',result)
    calls=[]
    def verifier(state,p,p_path,root):
        calls.append((state,p,p_path,root))
        return state
    monkeypatch.setattr(importer._control_importer,'verify_state',verifier)
    return plan,file,result,calls


def test_control_gate_delegates_full_thirty_case_validation_and_selects_exact_fifteen(importer,tmp_path,monkeypatch):
    plan,path,state,calls=control_fixture(importer,tmp_path,monkeypatch)
    result=importer.verify_controls(plan,tmp_path)
    assert len(calls)==1 and len(calls[0][0]['completed'])==30
    assert len(result['completed'])==15
    assert {case['experiment'] for case in result['completed']}=={'M041','M008','M036'}
    assert result['results_sha256']==importer.sha(path)


def test_partial_ch_cannot_finalize_market_results(importer,tmp_path,monkeypatch):
    plan,path,state,calls=control_fixture(importer,tmp_path,monkeypatch,status='running')
    assert importer.verify_controls(plan,tmp_path) is None
    assert len(calls)==1


@pytest.mark.parametrize('key',['windows','baseline_cache','full_cache'])
def test_control_windows_or_cache_tampering_is_rejected(importer,tmp_path,monkeypatch,key):
    plan,path,state,calls=control_fixture(importer,tmp_path,monkeypatch)
    if key=='windows':
        plan[key]=deepcopy(plan[key]);plan[key][0]['start']='2024-01-02'
    else:
        plan[key]=dict(sha256='0'*64)
    with pytest.raises(ValueError,match='controls differ'):
        importer.verify_controls(plan,tmp_path)
    assert calls==[]


def test_market_report_shows_controls_as_research_not_public_score(importer):
    cases=[dict(case_id=identity+'-PRIMARY24_25',metrics={key:1. for key in importer.METRICS})
           for identity in ['M047','M041','M008','M036']]
    report=importer.build_report(dict(status='complete',completed=cases[:1],control_completed=cases[1:],controls_pending=False),
        dict(windows=[dict(id='PRIMARY24_25')]))
    assert all('| '+identity+' |' in report for identity in ['M047','M041','M008','M036'])
    assert '正式综合分由比赛提交评测生成' in report


@pytest.mark.parametrize('changed',[None,('boosting_type','gbdt'),('drop_seed',8),('drop_rate',.2),
    ('skip_drop',0.),('max_drop',100),('uniform_drop',True),('objective','huber')])
def test_single_extra_model_registration_requires_the_actual_accepted_issuer(importer,tmp_path,monkeypatch,changed):
    from test_zr_refit_research_import import write
    monkeypatch.setattr(importer,'ROOT',tmp_path)
    source=tmp_path/'experiments/extra-test/source'
    scripts=tmp_path/'scripts';scripts.mkdir()
    dependencies={}
    for name in ['run_zr_refit_research.py','run_platform_validation.py','train_zr_dart.py',
                 'build_zr_dart.py','import_zr_dart.py','zr_refit_research_plan.json']:
        original=ROOT/('configs' if name.endswith('.json') else 'scripts')/name
        target=tmp_path/('configs' if name.endswith('.json') else 'scripts')/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(original.read_bytes())
        source.mkdir(parents=True,exist_ok=True)
        (source/name).write_bytes(original.read_bytes())
        dependencies[name]=importer.sha(original)
    notebooks={}
    for identity in ['M047','M008','M036']:
        path=write(tmp_path/f'notebooks/candidates/{identity}/factor.ipynb',dict(cells=[]))
        notebooks[identity]=dict(file=identity+'.ipynb',sha256=importer.sha(path))
        (source/(identity+'.ipynb')).write_bytes(path.read_bytes())
    model=dict(plan_id='extra-fit',status='complete',provenance=dict(plan_sha256='a'*64),
        params=dict(objective='regression',boosting_type='dart',drop_seed=7,drop_rate=.1,skip_drop=.5,max_drop=50,uniform_drop=False))
    if changed:
        model['params'][changed[0]]=changed[1]
    parameters=write(tmp_path/'experiments/extra-fit/parameters.json',model)
    accepted=write(parameters.parent/'training.json',dict(status='complete',model_sha256=importer.sha(parameters),
        plan_sha256='a'*64,feature_count=73,importer_sha256=dependencies['import_zr_dart.py']))
    (source/'M047-parameters.json').write_bytes(parameters.read_bytes())
    windows=[dict(id=name,start='2024-01-01 00:00:00',end='2025-12-30 23:59:59',
        role='previously_observed_research_period') for name in ['PRIMARY24_25','H2024_1','H2024_2','H2025_1','H2025_2']]
    plan=dict(plan_id='extra-test',script_sha256=importer.BASE_RESEARCH_SHA256,component_entry='M047',
        variants=['M047'],candidates=['M047'],notebooks=notebooks,
        parameters={'M047':dict(file='M047-parameters.json',sha256=importer.sha(parameters))},
        dependency_sha256=dependencies,windows=windows,calculation_window=dict(start=importer.PRIMARY[0],end=importer.PRIMARY[1]))
    plan_path=write(tmp_path/'configs/extra.json',plan);(source/plan_path.name).write_bytes(plan_path.read_bytes())
    if changed:
        with pytest.raises(ValueError,match='independently accepted'):
            importer.verify_registration(plan,plan_path,tmp_path)
        return
    assert len(importer.verify_registration(plan,plan_path,tmp_path)[1])==5
    evidence=importer.read(accepted);evidence['importer_sha256']='0'*64;write(accepted,evidence)
    with pytest.raises(ValueError,match='independently accepted'):
        importer.verify_registration(plan,plan_path,tmp_path)
