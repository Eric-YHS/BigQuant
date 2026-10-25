"""Market packaging retains all native gates and requires frozen CH controls."""

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path

import pytest

from test_zr_refit_preparation import prepared
from test_zr_refit_research_import import artifacts,write

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def market(prepared,monkeypatch):
    d=prepared
    root=d['root']
    spec=importlib.util.spec_from_file_location('extra_preparation_tested',ROOT/'scripts/prepare_zr_extra_submission.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module,'ROOT',root)
    control_plan=deepcopy(d['research_plan'])
    write(root/'configs/zr_refit_research_plan.json',control_plan)
    control_records=[deepcopy(case) for case in d['research']['completed'] if case['experiment'] in {'M041','M008','M036'}]
    snapshot=write(root/'experiments/research-test/control_evidence/control-ch-results.json',dict(status='complete',completed=control_records))
    nb=module.read(d['notebook'])
    nb['metadata']['gifp'].update(experiment='M046',algorithm='extra_trees')
    notebook=write(root/'notebooks/candidates/M046/factor.ipynb',nb)
    fingerprint=module.sha(notebook)
    old_cases=d['research']['completed']
    cases=[]
    for case in old_cases:
        if case['experiment']=='M041':
            case=deepcopy(case)
            case.update(case_id=case['case_id'].replace('M041','M046'),experiment='M046',
                notebook_sha256=fingerprint,component_source_notebook_sha256=fingerprint)
            cases.append(case)
    d['research'].update(completed=cases,variants=['M046'],candidates=['M046'],own_status='complete',
        controls_pending=False,control_completed=control_records,
        control_reference=dict(plan_id='control-ch',plan_sha256=module.sha(root/'configs/zr_refit_research_plan.json'),
            candidates=['M041','M008','M036']),control_results_sha256=module.sha(snapshot),
        comparison_components={'M046':d['research']['comparison_components']['M041']})
    rp=d['research_plan']
    rp.update(candidates=['M046'],variants=['M046'],component_entry='M046',
        notebooks={**{key:rp['notebooks'][key] for key in ['M008','M036']},'M046':dict(file='M046.ipynb',sha256=fingerprint)},
        parameters={'M046':rp['parameters']['M041']})
    write(d['research_path'],rp)
    d['research']['plan_sha256']=module.sha(d['research_path'])
    write(d['research_file'],d['research'])
    monkeypatch.setattr(module,'_verify_market_research',lambda research,*args,**kwargs:deepcopy(research))
    np=d['native_plan']
    native_runner=ROOT/'scripts/run_zr_extra_checks.py'
    from run_zr_extra_checks import DEPENDENCY_SHA256
    np.update(experiment='M046',notebook='M046.ipynb',notebook_sha256=fingerprint,
        script_sha256=module.sha(native_runner),dependency_sha256=DEPENDENCY_SHA256,
        prepared_execution={'runner_filename':native_runner.name})
    np['scope']['evaluations'][0]['case_id']='M046-PRIMARY24_25'
    write(d['native_path'],np)
    native_source=root/'experiments/native-test/source'
    write(native_source/d['native_path'].name,np)
    for destination in (root/'scripts'/native_runner.name,native_source/native_runner.name):
        destination.write_bytes(native_runner.read_bytes())
    (native_source/'M046.ipynb').write_bytes(notebook.read_bytes())
    d['native'].update(plan_sha256=module.sha(d['native_path']),notebook_sha256=fingerprint,script_sha256=module.sha(native_runner))
    d['native']['evaluations'][0]['case_id']='M046-PRIMARY24_25'
    write(d['native_file'],d['native'])
    return dict(d,module=module,notebook=notebook,snapshot=snapshot)


def invoke(data,check_only=False):
    return data['module'].prepare('M046',data['research_path'],data['native_path'],check_only)


def test_market_freeze_preserves_notebook_and_records_all_fifteen_controls(market):
    assert invoke(market,True)['status']=='ready'
    target=market['root']/'submissions/M046-20261025-prepared'
    assert not target.exists()
    assert invoke(market)['status']=='ready'
    assert (target/'M046.ipynb').read_bytes()==market['notebook'].read_bytes()
    manifest=market['module'].read(target/'manifest.json')
    assert manifest['algorithm']=='extra_trees'
    assert len(manifest['control_metrics'])==15
    assert len(manifest['evidence'])==8
    assert manifest['control_reference']['results_sha256']==market['module'].sha(market['snapshot'])
    assert invoke(market)['status']=='ready'


def test_pending_control_evidence_blocks_packaging(market):
    market['research'].update(controls_pending=True,control_completed=[])
    write(market['research_file'],market['research'])
    with pytest.raises(ValueError,match='thirty CH control cases'):
        invoke(market)


def test_changed_completed_control_snapshot_blocks_packaging(market):
    market['snapshot'].write_bytes(b'changed')
    with pytest.raises(ValueError,match='snapshot is missing or changed'):
        invoke(market)


@pytest.mark.parametrize('change',[
    lambda n:n['completed'][0]['checks'][0].update(max_absolute_difference=1e-6),
    lambda n:n['scope'].update(coverage_validated=False),
    lambda n:n['evaluations'][0]['metrics'].update(ic_mean=2.),
])
def test_inherited_native_proofs_still_block_bad_market_packages(market,change):
    change(market['native'])
    write(market['native_file'],market['native'])
    with pytest.raises(ValueError):
        invoke(market)


def test_market_native_dependency_snapshot_cannot_change(market):
    path=market['root']/'experiments/native-test/source/run_zr_refit_checks.py'
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='dependency changed'):
        invoke(market)
