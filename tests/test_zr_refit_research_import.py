"""Import partial/full refit aggregates while preserving source and model lineage."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('zr_refit_research_import_tested',ROOT/'scripts/import_zr_refit_research.py')
imp=importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    return path


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture
def artifacts(tmp_path,monkeypatch):
    monkeypatch.setattr(imp,'ROOT',tmp_path)
    script_dir=tmp_path/'scripts'
    script_dir.mkdir()
    runner=script_dir/'run_zr_refit_research.py'
    runner.write_text("def source(path):\n    return path.read_text(encoding='utf-8')\n"
        "def derive_shared_component_source(text, identities):\n    return text+'|'.join(identities)\n",encoding='utf-8')
    helper=script_dir/'run_platform_validation.py'
    helper.write_text('# frozen helper\n',encoding='utf-8')
    plan_id='research-test'
    folder=tmp_path/'experiments'/plan_id/'source'
    folder.mkdir(parents=True)
    (folder/runner.name).write_bytes(runner.read_bytes())
    (folder/helper.name).write_bytes(helper.read_bytes())
    notebooks={}
    parameters={}
    for identity in ('M008','M036','M041','M042','M043','M044'):
        nb=write(tmp_path/'notebooks/candidates'/identity/'factor.ipynb',{'cells':[],'identity':identity})
        (folder/(identity+'.ipynb')).write_bytes(nb.read_bytes())
        notebooks[identity]=dict(file=identity+'.ipynb',sha256=imp.sha(nb))
        if identity in ('M008','M036'):
            continue
        training_id='train-'+identity
        model=dict(plan_id=training_id,status='complete',provenance=dict(plan_sha256=fingerprint(training_id)))
        parameter=write(tmp_path/'experiments'/training_id/'parameters.json',model)
        write(parameter.parent/'training.json',dict(status='complete',model_sha256=imp.sha(parameter),
            plan_sha256=model['provenance']['plan_sha256']))
        name=identity+'-parameters.json'
        (folder/name).write_bytes(parameter.read_bytes())
        parameters[identity]=dict(file=name,sha256=imp.sha(parameter))
    windows=[dict(id='PRIMARY24_25',start=imp.PRIMARY[0],end=imp.PRIMARY[1],role='previously_observed_research_period'),
        dict(id='H2024_1',start='2024-01-01 00:00:00',end='2024-06-30 23:59:59',role='previously_observed_research_period')]
    plan=dict(plan_id=plan_id,component_entry='M041',variants=['M041','M042','M043','M044'],
        candidates=list(notebooks),notebooks=notebooks,parameters=parameters,script_sha256=imp.sha(runner),
        calculation_window=dict(start=imp.PRIMARY[0],end=imp.PRIMARY[1]),windows=windows,
        baseline_cache=dict(file='/cloud/base.parquet',sha256=fingerprint('base')),
        full_cache=dict(file='/cloud/full.parquet',sha256=fingerprint('full')))
    plan_path=write(tmp_path/'configs/plan.json',plan)
    write(folder/plan_path.name,plan)
    assembled={identity:dict(sha256=fingerprint(identity),rows=10000) for identity in plan['variants']}
    component=dict(context=imp.derived_context(plan,folder),sha256=fingerprint('narrow'),rows=10000,sections=50,
        compute_seconds=30.,assembled=assembled)
    provenance=dict(baseline_file_sha256=plan['baseline_cache']['sha256'],
        full_components_file_sha256=plan['full_cache']['sha256'],refit_components=component,
        common_feature_source_equal=True,source_component_standardization='same raw source grid; before official pool merge',
        parameters_sha256={identity:item['sha256'] for identity,item in parameters.items()})
    comparison={identity:dict(base='/cloud/base.parquet',components='/cloud/'+identity+'-components.parquet',
        base_sha256=plan['baseline_cache']['sha256'],components_sha256=assembled[identity]['sha256'],
        **plan['calculation_window']) for identity in plan['variants']}
    completed=[dict(case_id=identity+'-'+window['id'],experiment=identity,
        start=window['start'],end=window['end'],role=window['role'],notebook_sha256=notebooks[identity]['sha256'],
        component_source_notebook_sha256=notebooks['M041']['sha256'],
        metrics={key:1. for key in imp.METRICS},rows=9000,sections=30,min_rows_per_section=299,
        evaluation_seconds=5.,completed_at='2026-10-25T08:00:00+00:00')
        for identity in plan['candidates'] for window in windows]
    state=dict(plan_id=plan_id,plan_sha256=imp.sha(plan_path),status='complete',completed=completed,
        component_cache_provenance=provenance,comparison_components=comparison,started_at='2026-10-25T07:00:00+00:00',
        completed_at='2026-10-25T08:00:00+00:00')
    return tmp_path,plan_path,plan,state


def test_complete_state_records_each_candidate_once_without_double_baseline(artifacts):
    root,path,plan,state=artifacts
    result=imp.verify_state(state,plan,path)
    assert len(result['completed'])==12
    assert len([case for case in result['completed'] if case['experiment']=='M008'])==2
    assert set(result['comparison_components'])==set(plan['variants'])


def test_partial_state_can_expose_candidate_primary_before_later_cases_finish(artifacts):
    root,path,plan,state=artifacts
    state.update(status='running',completed=state['completed'][:5])
    state.pop('completed_at')
    result=imp.verify_state(state,plan,path)
    assert result['status']=='running'
    assert result['completed'][-1]['case_id']=='M041-PRIMARY24_25'


def test_early_partial_state_allows_no_computed_components(artifacts):
    root,path,plan,state=artifacts
    state.update(status='running',completed=[])
    state.pop('component_cache_provenance')
    state.pop('comparison_components')
    assert imp.verify_state(state,plan,path)['completed']==[]


@pytest.mark.parametrize('change',[
    lambda s:s.update(plan_sha256='0'*64),
    lambda s:s.update(status='unknown'),
    lambda s:s['completed'].append(deepcopy(s['completed'][0])),
    lambda s:s['completed'].pop(),
    lambda s:s['completed'][0].update(case_id='M999-PRIMARY24_25'),
    lambda s:s['completed'][0].update(start='2024-01-02 00:00:00'),
    lambda s:s['completed'][0].update(end='2025-12-29 23:59:59'),
    lambda s:s['completed'][0].update(role='holdout'),
    lambda s:s['completed'][0].update(notebook_sha256='0'*64),
    lambda s:s['completed'][0].update(component_source_notebook_sha256='0'*64),
    lambda s:s['completed'][0]['metrics'].pop('turnover'),
    lambda s:s['completed'][0]['metrics'].update(ic_ir=float('inf')),
    lambda s:s['completed'][0]['metrics'].update(turnover=True),
    lambda s:s['completed'][0].update(rows=1),
    lambda s:s['completed'][0].update(sections=True),
    lambda s:s['completed'][0].update(evaluation_seconds=-1.),
    lambda s:s['completed'][0].update(completed_at='invalid'),
    lambda s:s['completed'][0].update(raw_rows=[]),
    lambda s:s.pop('component_cache_provenance'),
    lambda s:s['component_cache_provenance'].update(common_feature_source_equal=False),
    lambda s:s['component_cache_provenance']['parameters_sha256'].update(M041='0'*64),
    lambda s:s['component_cache_provenance']['refit_components']['context'].update(end='2025-12-29'),
    lambda s:s['component_cache_provenance']['refit_components'].update(rows=True),
    lambda s:s['component_cache_provenance']['refit_components'].update(raw_rows=[]),
    lambda s:s['component_cache_provenance']['refit_components']['assembled']['M041'].update(rows=1),
    lambda s:s['comparison_components'].pop('M041'),
    lambda s:s['comparison_components']['M041'].update(start='2024-01-02'),
    lambda s:s['comparison_components']['M041'].update(components_sha256='0'*64),
    lambda s:s['comparison_components']['M041'].update(raw_rows=[]),
])
def test_rejects_unregistered_cases_raw_fields_or_lineage_drift(artifacts,change):
    root,path,plan,state=artifacts
    change(state)
    with pytest.raises(ValueError):
        imp.verify_state(state,plan,path)


@pytest.mark.parametrize('relative',[
    'experiments/research-test/source/plan.json',
    'experiments/research-test/source/run_zr_refit_research.py',
    'experiments/research-test/source/run_platform_validation.py',
    'experiments/research-test/source/M041.ipynb',
    'notebooks/candidates/M041/factor.ipynb',
    'experiments/research-test/source/M041-parameters.json',
    'experiments/train-M041/parameters.json',
])
def test_frozen_source_notebook_and_accepted_parameter_hashes_are_checked(artifacts,relative):
    root,path,plan,state=artifacts
    target=root/relative
    target.write_text(target.read_text(encoding='utf-8')+'\n',encoding='utf-8')
    with pytest.raises(ValueError):
        imp.verify_state(state,plan,path)


def test_accepted_parameter_training_evidence_must_match(artifacts):
    root,path,plan,state=artifacts
    evidence=root/'experiments/train-M041/training.json'
    data=imp.read(evidence)
    data['model_sha256']='0'*64
    write(evidence,data)
    with pytest.raises(ValueError,match='accepted training artifact'):
        imp.verify_state(state,plan,path)


def test_exports_allowlisted_json_csv_and_report_without_runtime_or_error_secrets(artifacts):
    root,path,plan,state=artifacts
    state.update(pid=123,process_created=123.5,error='secret-value',traceback='secret-value',
        personal_coordination={'token':'secret-value'})
    state_path=write(root/'state.json',state)
    public=imp.import_state(state_path,report=True)
    folder=root/'experiments/research-test'
    text=(folder/'results.json').read_text(encoding='utf-8')
    assert 'secret-value' not in text and 'process_created' not in text
    assert len((folder/'metrics.csv').read_text(encoding='utf-8').splitlines())==13
    report=(root/'docs/ROUND13_REFIT_RESULTS.md').read_text(encoding='utf-8')
    assert '| M041 | 1.000000' in report
    assert public['status']=='complete'


def test_import_can_advance_partial_but_cannot_change_completed_metrics(artifacts):
    root,path,plan,state=artifacts
    full=deepcopy(state)
    state.update(status='running',completed=state['completed'][:5])
    state_path=write(root/'state.json',state)
    imp.import_state(state_path,path)
    write(state_path,full)
    assert len(imp.import_state(state_path,path)['completed'])==12
    full['completed'][0]['metrics']['ic_mean']=2.
    write(state_path,full)
    with pytest.raises(ValueError,match='alter an already recorded result'):
        imp.import_state(state_path,path)
