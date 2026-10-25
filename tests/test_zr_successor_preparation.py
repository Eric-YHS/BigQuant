"""M036 packaging binds native evidence to the exact frozen successor and caches."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

@pytest.fixture
def evidence(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('successor_packager',ROOT/'scripts/prepare_zr_successor_submission.py')
    prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
    plan=read(ROOT/'configs/zr_successor_native_checks_plan.json')
    native=deepcopy(read(ROOT/'experiments/zr-refit-native-checks-20261025-cj/checks.json'))
    research=read(ROOT/'experiments/zr-refit-models-20261025-ch/results.json')
    primary=next(case for case in research['completed'] if case['case_id']=='M036-PRIMARY24_25')
    plan_path=tmp_path/'configs/zr_successor_native_checks_plan.json'
    plan_path.parent.mkdir();plan_path.write_text(json.dumps(plan),encoding='utf-8')
    source=tmp_path/'experiments'/plan['plan_id']/'source';source.mkdir(parents=True)
    (source/plan_path.name).write_bytes(plan_path.read_bytes())
    for name in ('run_zr_successor_checks.py','run_platform_validation.py'):
        (source/name).write_bytes((ROOT/'scripts'/name).read_bytes())
        target=tmp_path/'scripts'/name;target.parent.mkdir(exist_ok=True);target.write_bytes((ROOT/'scripts'/name).read_bytes())
    (source/'M036.ipynb').write_bytes((ROOT/'notebooks/candidates/M036/factor.ipynb').read_bytes())
    # This is synthetic verification input, never saved as research/native evidence.
    native.update(plan_id=plan['plan_id'],plan_sha256=prep.sha(plan_path),
        notebook_sha256=plan['notebook_sha256'],script_sha256=plan['script_sha256'])
    native['scope']['comparison_components']=deepcopy(plan['scope']['comparison_components'])
    native['evaluations']=[dict(case_id=primary['case_id'],start=primary['start'],end=primary['end'],
        rows=primary['rows'],sections=primary['sections'],metrics=deepcopy(primary['metrics']))]
    monkeypatch.setattr(prep,'ROOT',tmp_path)
    return prep,native,plan,plan_path,primary,research


def invoke(data):
    prep,native,plan,path,primary,research=data
    return prep.verify_native(native,plan,path,'M036',plan['notebook_sha256'],primary,research)


def test_complete_exact_candidate_native_contract_can_be_verified(evidence):
    invoke(evidence)

@pytest.mark.parametrize('change',[
    lambda n:n.update(notebook_sha256='0'*64),
    lambda n:n.update(script_sha256='0'*64),
    lambda n:n['completed'].pop(),
    lambda n:n['scope'].update(sections=19375),
    lambda n:n['scope']['scored_input_comparison'].update(max_absolute_difference=1e-6),
    lambda n:n['evaluations'][0]['metrics'].update(ic_mean=.123),
    lambda n:n.update(process_peak_rss_mb=float('nan')),
])
def test_other_candidate_or_incomplete_native_evidence_is_rejected(evidence,change):
    change(evidence[1])
    with pytest.raises(ValueError):invoke(evidence)


def test_changed_full_component_lineage_is_rejected(evidence):
    evidence[-1]['component_cache_provenance']['full_components_file_sha256']='0'*64
    with pytest.raises(ValueError,match='scored comparison'):invoke(evidence)


def test_real_frozen_research_and_metadata_reach_check_only_with_synthetic_native(evidence,monkeypatch):
    prep,native,plan,_,_,_=evidence
    monkeypatch.setattr(prep,'ROOT',ROOT)
    plan_path=ROOT/'configs/zr_successor_native_checks_plan.json'
    native_path=ROOT/'experiments'/plan['plan_id']/'checks.json'
    native['plan_sha256']=prep.sha(plan_path)
    original_read,original_sha=prep.read,prep.sha
    original_is_file=Path.is_file
    original_exists=Path.exists
    prepared_path=ROOT/'submissions/M036-20261025-prepared'
    monkeypatch.setattr(Path,'exists',lambda path:False if path==prepared_path else original_exists(path))
    monkeypatch.setattr(Path,'is_file',lambda path:True if path==native_path else original_is_file(path))
    monkeypatch.setattr(prep,'read',lambda path:deepcopy(native) if Path(path)==native_path else original_read(path))
    monkeypatch.setattr(prep,'sha',lambda path:'a'*64 if Path(path)==native_path else original_sha(path))
    assert prep.prepare('M036',ROOT/'configs/zr_refit_research_plan.json',plan_path,check_only=True)['status']=='ready'


def test_native_execution_and_runtime_gate_matches_frozen_refit_safeguards():
    import ast
    old=ast.parse((ROOT/'scripts/prepare_zr_refit_submission.py').read_text(encoding='utf-8'))
    new=ast.parse((ROOT/'scripts/prepare_zr_successor_submission.py').read_text(encoding='utf-8'))
    def node(module,name):return next(v for v in module.body if isinstance(v,ast.FunctionDef) and v.name==name)
    for name in ('verify_counts','verify_metrics','finite','positive'):
        assert ast.dump(node(old,name),include_attributes=False)==ast.dump(node(new,name),include_attributes=False)
