"""M046 changes only the candidate whitelist and pins inherited native gates."""

import importlib.util
from pathlib import Path

import pytest

from test_zr_refit_checks import plan as refit_plan

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('extra_native_tested',ROOT/'scripts/run_zr_extra_checks.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_m045_requires_exact_hashed_parent_and_preserves_native_plan_checks(checker,tmp_path):
    p=refit_plan(checker,tmp_path)
    p.update(experiment='M046',dependency_sha256=checker.DEPENDENCY_SHA256)
    checker.validate_plan(p)
    p['scope']['comparison_components']['end']='2025-12-29 23:59:59'
    with pytest.raises(ValueError):
        checker.validate_plan(p)


@pytest.mark.parametrize('candidate',['M041','M042','M043','M044'])
def test_new_checker_does_not_accept_old_candidate_ids(checker,tmp_path,candidate):
    p=refit_plan(checker,tmp_path)
    p.update(experiment=candidate,dependency_sha256=checker.DEPENDENCY_SHA256)
    with pytest.raises(ValueError):
        checker.validate_plan(p)


def test_missing_or_changed_parent_fingerprint_is_rejected(checker,tmp_path):
    p=refit_plan(checker,tmp_path)
    p['experiment']='M046'
    with pytest.raises(ValueError,match='dependency'):
        checker.validate_plan(p)


def test_all_native_execution_and_equality_gates_are_unchanged(checker,monkeypatch):
    import run_zr_refit_checks as base
    for name in ('run','compare_frames','scored_reference','peak_rss_mb'):
        left,right=getattr(checker,name).__code__,getattr(base,name).__code__
        assert left.co_code==right.co_code and left.co_names==right.co_names
    assert checker.REQUESTS==base.REQUESTS
    assert checker.SCOPE==base.SCOPE
