"""Reject incomplete delivery evidence using isolated, synthetic native records."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest


@pytest.fixture
def preparation_project(tmp_path, monkeypatch):
    real = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('round12_preparation_tested', real / 'scripts/prepare_round12_submission.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / 'isolated-evidence-project'
    (root / 'configs').mkdir(parents=True)
    for name in ['tree_feature_availability_plan.json', 'current_tree_extension_plan.json', 'current_tree_extension_checks_plan.json']:
        shutil.copyfile(real / 'configs' / name, root / 'configs' / name)
    audit_plan = json.loads((root / 'configs/tree_feature_availability_plan.json').read_text(encoding='utf-8'))
    native_plan_path = root / 'configs/current_tree_extension_checks_plan.json'
    native_plan = json.loads(native_plan_path.read_text(encoding='utf-8'))
    evidence = {
        'native': root / 'experiments' / module.NATIVE_PLAN / 'checks.json',
        'research': root / 'experiments' / module.RESEARCH_PLAN / 'results.json',
        'audit': root / 'experiments' / audit_plan['plan_id'] / 'summary.json',
    }
    for identity in ['M027', 'M031', 'M033', 'M035']:
        target = root / f'notebooks/candidates/{identity}/factor.ipynb'
        target.parent.mkdir(parents=True)
        shutil.copyfile(real / f'notebooks/candidates/{identity}/factor.ipynb', target)
    for plan_id in [module.NATIVE_PLAN, module.RESEARCH_PLAN, audit_plan['plan_id']]:
        shutil.copytree(real / 'experiments' / plan_id / 'source', root / 'experiments' / plan_id / 'source')
    research = json.loads((real / 'experiments' / module.RESEARCH_PLAN / 'results.json').read_text(encoding='utf-8'))
    audit = json.loads((real / 'experiments' / audit_plan['plan_id'] / 'summary.json').read_text(encoding='utf-8'))
    primary = next(case for case in research['completed'] if case['case_id'] == 'M035-PRIMARY24_25')
    # This native record is synthetic and lives exclusively under pytest tmp_path.
    # It exercises evidence validation without asserting completion of the cloud job.
    native = dict(plan_id=module.NATIVE_PLAN,
        plan_sha256=hashlib.sha256(native_plan_path.read_bytes()).hexdigest(),
        notebook_sha256=native_plan['notebook_sha256'], script_sha256=native_plan['script_sha256'],
        status='complete', process_peak_rss_mb=4096.,
        completed=[dict(request_id=case['id'], start=case['start'], end=case['end'], rows=100, sections=16,
            compute_seconds=1., checks=[dict(request=kind, rows=50, max_absolute_difference=0.)
                                       for kind in ['prefix', 'intraday_suffix']]) for case in native_plan['requests']],
        scope=dict(start=native_plan['scope']['start'], end=native_plan['scope']['end'], rows=1000,
            sections=80, min_rows_per_section=10, output_columns=['date', 'instrument', 'factor'],
            coverage_validated=True, compute_seconds=1.,
            yearly_coverage=[dict(year=year, rows=200, sections=16) for year in range(2021, 2026)],
            scored_input_comparison=dict(start=primary['start'], end=primary['end'], rows=primary['rows'],
                keys_equal=True, max_absolute_difference=0.)),
        evaluations=[dict(case_id=primary['case_id'], start=primary['start'], end=primary['end'],
                          metrics=copy.deepcopy(primary['metrics']), rows=primary['rows'],
                          sections=primary['sections'], evaluation_seconds=1.)])
    records = {'native': native, 'research': research, 'audit': audit}
    monkeypatch.setattr(module, 'ROOT', root)

    def write():
        for kind, path in evidence.items():
            path.write_text(json.dumps(records[kind]), encoding='utf-8')
    write()

    def run():
        write()
        module.prepare(check_only=True)
        assert not (root / 'submissions').exists()

    return records, evidence, run, module, root


def test_complete_synthetic_evidence_checks_without_creating_delivery_files(preparation_project, capsys):
    _, _, run, _, _ = preparation_project
    run()
    assert json.loads(capsys.readouterr().out)['status'] == 'ready'


@pytest.mark.parametrize('missing', ['native', 'research', 'audit'])
def test_missing_evidence_reports_waiting_and_does_not_prepare(preparation_project, capsys, missing):
    _, evidence, _, module, root = preparation_project
    evidence[missing].unlink()
    module.prepare(check_only=True)
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'waiting'
    assert len(result['pending']) == 1
    assert not (root / 'submissions').exists()


@pytest.mark.parametrize('kind', ['native', 'research', 'audit'])
def test_partial_status_never_becomes_ready(preparation_project, kind):
    records, _, run, _, _ = preparation_project
    records[kind]['status'] = 'running'
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize('corruption', ['empty_overlap_checks', 'nonfinite_overlap', 'duplicate_requests'])
def test_structurally_partial_native_evidence_cannot_become_ready(preparation_project, corruption):
    records, _, run, _, _ = preparation_project
    native = records['native']
    if corruption == 'empty_overlap_checks':
        for case in native['completed']:
            case['checks'] = []
    elif corruption == 'nonfinite_overlap':
        native['completed'][0]['checks'][0]['max_absolute_difference'] = float('nan')
    else:
        native['completed'][1] = copy.deepcopy(native['completed'][0])
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize('corruption', ['empty_metrics', 'nonfinite_metric', 'missing_metric'])
def test_incomplete_native_reproduction_metrics_cannot_become_ready(preparation_project, corruption):
    records, _, run, _, _ = preparation_project
    metrics = records['native']['evaluations'][0]['metrics']
    if corruption == 'empty_metrics':
        metrics.clear()
    elif corruption == 'nonfinite_metric':
        metrics['ic_mean'] = float('nan')
    else:
        metrics.pop('turnover')
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize('kind', ['native', 'research'])
def test_evidence_from_a_different_registered_plan_is_rejected(preparation_project, kind):
    records, _, run, _, _ = preparation_project
    records[kind]['plan_id'] = 'unrelated-plan'
    records[kind]['plan_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        run()


def test_freezes_byte_identical_notebook_and_complete_manifest_only_under_tmp_root(preparation_project):
    records, evidence, _, module, root = preparation_project
    module.prepare(check_only=False)
    target = root / 'submissions/M035-20261025-prepared'
    original = root / 'notebooks/candidates/M035/factor.ipynb'
    prepared = target / 'M035.ipynb'
    assert prepared.read_bytes() == original.read_bytes()
    manifest = json.loads((target / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['notebook_sha256'] == hashlib.sha256(prepared.read_bytes()).hexdigest()
    assert set(manifest['annual_metrics']) == {'2024', '2025'}
    assert manifest['native_verification']['scope'] == records['native']['scope']
    assert manifest['feature_availability_audit']['all_prefix_lists_match'] is True
    assert manifest['feature_availability_audit']['months'] == 60
    assert set(manifest['evidence']) == {'native', 'research', 'feature_audit'}
    for kind, path in evidence.items():
        key = 'feature_audit' if kind == 'audit' else kind
        assert manifest['evidence'][key]['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    readme = (target / 'README.md').read_text(encoding='utf-8')
    assert 'M035.ipynb' in readme and manifest['notebook_sha256'] in readme
    assert '1,000' in readme


@pytest.mark.parametrize('corruption', ['empty_annual_metrics', 'nonfinite_annual_metric', 'annual_dates', 'comparison_dates'])
def test_rejects_incomplete_annual_evidence_or_misaligned_scored_period(preparation_project, corruption):
    records, _, run, _, _ = preparation_project
    annual = next(case for case in records['research']['completed'] if case['case_id'] == 'M035-Y2025')
    if corruption == 'empty_annual_metrics':
        annual['metrics'].clear()
    elif corruption == 'nonfinite_annual_metric':
        annual['metrics']['sharpe_ratio'] = float('nan')
    elif corruption == 'annual_dates':
        annual['start'] = '2025-02-01 00:00:00'
    else:
        records['native']['scope']['scored_input_comparison']['end'] = '2025-12-29 23:59:59'
    with pytest.raises(ValueError):
        run()
