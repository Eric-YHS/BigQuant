"""Preparation requires complete research, native reproduction and frozen bytes."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from test_zr_refit_research_import import artifacts,write


ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def prepared(artifacts,monkeypatch):
    root,research_path,research_plan,research=artifacts
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('refit_preparation_tested',ROOT/'scripts/prepare_zr_refit_submission.py')
    prep=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    monkeypatch.setattr(prep,'ROOT',root)
    folder=root/'experiments'/research_plan['plan_id']/'source'
    model_path=root/'experiments/train-M041/parameters.json'
    model=prep.read(model_path)
    model['features']=['feature']
    write(model_path,model)
    fingerprint=prep.sha(model_path)
    write(model_path.parent/'training.json',dict(status='complete',model_sha256=fingerprint,
        plan_sha256=model['provenance']['plan_sha256']))
    (folder/'M041-parameters.json').write_bytes(model_path.read_bytes())
    research_plan['parameters']['M041']['sha256']=fingerprint
    code='def main(datasources, start_date, end_date):\n    return None\n'
    nb=dict(cells=[dict(cell_type='code',source=code,outputs=[],execution_count=None)],metadata=dict(gifp=dict(
        experiment='M041',algorithm='l2',source_sha256=hashlib.sha256(code.encode()).hexdigest(),
        refit_parameters_sha256=fingerprint,training_provenance=model['provenance'],refit_feature_count=1)))
    notebook=write(root/'notebooks/candidates/M041/factor.ipynb',nb)
    fingerprint=prep.sha(notebook)
    (folder/'M041.ipynb').write_bytes(notebook.read_bytes())
    research_plan['notebooks']['M041']['sha256']=fingerprint
    for name,start,end in [('H2024_2','2024-07-01 00:00:00','2024-12-31 23:59:59'),
        ('H2025_1','2025-01-01 00:00:00','2025-06-30 23:59:59'),
        ('H2025_2','2025-07-01 00:00:00','2025-12-30 23:59:59')]:
        research_plan['windows'].append(dict(id=name,start=start,end=end,role='previously_observed_research_period'))
    write(research_path,research_plan)
    write(folder/research_path.name,research_plan)
    research['plan_sha256']=prep.sha(research_path)
    template=research['completed'][0]
    cases=[]
    for identity in research_plan['candidates']:
        for window in research_plan['windows']:
            case=deepcopy(template)
            sections=7728 if window['id']=='PRIMARY24_25' else 1932
            case.update(case_id=identity+'-'+window['id'],experiment=identity,
                start=window['start'],end=window['end'],role=window['role'],
                notebook_sha256=research_plan['notebooks'][identity]['sha256'],
                component_source_notebook_sha256=fingerprint,rows=sections*300,sections=sections,min_rows_per_section=300)
            cases.append(case)
    research['completed']=cases
    provenance=research['component_cache_provenance']
    provenance['parameters_sha256']['M041']=research_plan['parameters']['M041']['sha256']
    # The registration fixture uses a source-only AST transformer.
    text=(folder/'M041.ipynb').read_text(encoding='utf-8')
    provenance['refit_components']['context'].update(derived_source_sha256=hashlib.sha256(
        (text+'|'.join(research_plan['variants'])).encode()).hexdigest(),
        notebook_sha256={key:research_plan['notebooks'][key]['sha256'] for key in research_plan['variants']})
    research_file=write(root/'experiments'/research_plan['plan_id']/'results.json',research)
    from run_zr_refit_checks import REQUESTS,SCOPE
    runner=ROOT/'scripts/run_zr_refit_checks.py'
    (root/'scripts'/runner.name).write_bytes(runner.read_bytes())
    native_plan=dict(plan_id='native-test',experiment='M041',blend_kind='zr_refit',
        notebook='M041.ipynb',notebook_sha256=fingerprint,script_sha256=prep.sha(runner),
        requests=deepcopy(REQUESTS),absolute_tolerance=1e-7,datasources={'bar1m':'authorized'},
        prepared_execution={'runner_filename':runner.name},scope=dict(start=SCOPE[0],end=SCOPE[1],
        comparison_components=deepcopy(research['comparison_components']['M041']),
        evaluations=[dict(case_id='M041-PRIMARY24_25',start=research_plan['calculation_window']['start'],
            end=research_plan['calculation_window']['end'],expected_metrics={key:1. for key in prep.METRICS})]))
    native_path=write(root/'configs/checks.json',native_plan)
    native_folder=root/'experiments/native-test/source'
    write(native_folder/native_path.name,native_plan)
    (native_folder/runner.name).write_bytes(runner.read_bytes())
    (native_folder/'M041.ipynb').write_bytes(notebook.read_bytes())
    (native_folder/'run_platform_validation.py').write_bytes((root/'scripts/run_platform_validation.py').read_bytes())
    primary=next(case for case in cases if case['case_id']=='M041-PRIMARY24_25')
    years=[dict(year=year,sections=sections,rows=sections*300) for year,sections in
        zip(range(2021,2026),[3904,3872,3872,3872,3856])]
    native=dict(plan_id='native-test',plan_sha256=prep.sha(native_path),status='complete',
        notebook_sha256=fingerprint,script_sha256=native_plan['script_sha256'],process_peak_rss_mb=7000.,
        completed=[dict(request_id=case['id'],start=case['start'],end=case['end'],rows=4800,sections=16,
            compute_seconds=10.,checks=[dict(request=name,rows=2400,max_absolute_difference=0.)
                for name in ['prefix','intraday_suffix']]) for case in REQUESTS],
        scope=dict(start=SCOPE[0],end=SCOPE[1],rows=19376*300,sections=19376,min_rows_per_section=300,
            yearly_coverage=years,compute_seconds=1200.,output_columns=['date','instrument','factor'],coverage_validated=True,
            scored_input_comparison=dict(rows=primary['rows'],max_absolute_difference=0.,keys_equal=True,
                start=primary['start'],end=primary['end']),comparison_components=deepcopy(native_plan['scope']['comparison_components'])),
        evaluations=[dict(case_id=primary['case_id'],start=primary['start'],end=primary['end'],
            metrics=deepcopy(primary['metrics']),rows=primary['rows'],sections=primary['sections'])])
    native_file=write(root/'experiments/native-test/checks.json',native)
    return dict(prep=prep,root=root,research_path=research_path,research_plan=research_plan,
        research=research,research_file=research_file,native_path=native_path,native_plan=native_plan,
        native=native,native_file=native_file,notebook=notebook)


def invoke(data,check_only=False):
    return data['prep'].prepare('M041',data['research_path'],data['native_path'],check_only)


def test_check_only_gates_all_evidence_without_writing_and_freeze_preserves_bytes(prepared):
    data=prepared
    assert invoke(data,True)['status']=='ready'
    target=data['root']/'submissions/M041-20261025-prepared'
    assert not target.exists()
    result=invoke(data)
    assert result['status']=='ready'
    assert (target/'M041.ipynb').read_bytes()==data['notebook'].read_bytes()
    manifest=data['prep'].read(target/'manifest.json')
    assert manifest['algorithm']=='l2'
    assert len(manifest['half_year_metrics'])==4
    assert manifest['native_verification']['scope']['sections']==19376
    assert len(manifest['evidence'])==6
    readme=(target/'README.md').read_text(encoding='utf-8')
    assert 'IC 1.000000' in readme and '0.92' not in readme
    original={path.name:path.read_bytes() for path in target.iterdir()}
    assert invoke(data)['status']=='ready'
    assert {path.name:path.read_bytes() for path in target.iterdir()}==original


def test_missing_native_evidence_keeps_artifact_unprepared(prepared):
    prepared['native_file'].unlink()
    result=invoke(prepared)
    assert result['status']=='waiting' and result['pending']==['native']
    assert not (prepared['root']/'submissions').exists()


def test_missing_native_plan_waits_without_reading_unavailable_evidence(prepared):
    prepared['native_path'].unlink()
    assert invoke(prepared)['pending']==['native_check_plan']


def test_relative_cli_plan_paths_prepare_the_same_artifact(prepared,monkeypatch):
    monkeypatch.chdir(prepared['root'])
    assert prepared['prep'].prepare('M041','configs/plan.json','configs/checks.json')['status']=='ready'


@pytest.mark.parametrize('change',[
    lambda n:n.update(status='running'),
    lambda n:n.update(notebook_sha256='0'*64),
    lambda n:n.update(script_sha256='0'*64),
    lambda n:n['completed'].pop(),
    lambda n:n['completed'][0]['checks'].pop(),
    lambda n:n['completed'][0]['checks'][0].update(max_absolute_difference=1e-6),
    lambda n:n['completed'][0]['checks'][0].update(max_absolute_difference=-1.),
    lambda n:n['scope'].update(coverage_validated=False),
    lambda n:n['scope'].update(sections=19375),
    lambda n:n['scope'].update(rows=n['scope']['rows']+1),
    lambda n:n['scope']['yearly_coverage'][0].update(sections=1),
    lambda n:n['scope']['scored_input_comparison'].update(keys_equal=False),
    lambda n:n['scope']['scored_input_comparison'].update(rows=1),
    lambda n:n['scope']['scored_input_comparison'].update(max_absolute_difference=float('nan')),
    lambda n:n['evaluations'].clear(),
    lambda n:n['evaluations'][0]['metrics'].update(turnover=1.01),
    lambda n:n['evaluations'][0]['metrics'].pop('max_drawdown'),
    lambda n:n['evaluations'][0].update(rows=1),
    lambda n:n.update(process_peak_rss_mb=float('inf')),
])
def test_incomplete_tampered_native_scope_or_metrics_cannot_be_packaged(prepared,change):
    change(prepared['native'])
    write(prepared['native_file'],prepared['native'])
    with pytest.raises(ValueError):
        invoke(prepared)


@pytest.mark.parametrize('relative',[
    'scripts/run_zr_refit_checks.py',
    'experiments/native-test/source/run_zr_refit_checks.py',
    'experiments/native-test/source/checks.json',
    'experiments/native-test/source/M041.ipynb',
    'experiments/native-test/source/run_platform_validation.py',
    'experiments/research-test/source/run_zr_refit_research.py',
    'experiments/train-M041/parameters.json',
])
def test_stale_source_plan_notebook_and_parameter_artifacts_fail(prepared,relative):
    path=prepared['root']/relative
    path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError):
        invoke(prepared)


def test_partial_research_is_not_a_submission_gate(prepared):
    prepared['research']['status']='running'
    write(prepared['research_file'],prepared['research'])
    with pytest.raises(ValueError,match='Complete all registered research'):
        invoke(prepared)


def test_tampered_existing_package_is_never_overwritten(prepared):
    invoke(prepared)
    target=prepared['root']/'submissions/M041-20261025-prepared/M041.ipynb'
    target.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Existing prepared artifact differs'):
        invoke(prepared)
    assert target.read_bytes()==b'changed'


@pytest.mark.parametrize('name',['manifest.json','README.md'])
def test_changed_prepared_metrics_or_instructions_are_detected(prepared,name):
    invoke(prepared)
    path=prepared['root']/'submissions/M041-20261025-prepared'/name
    if name=='manifest.json':
        manifest=prepared['prep'].read(path)
        manifest['primary_metrics']['ic_mean']=99.
        write(path,manifest)
    else:
        path.write_text('changed instructions',encoding='utf-8')
    with pytest.raises(ValueError,match='Existing prepared artifact differs'):
        invoke(prepared)
