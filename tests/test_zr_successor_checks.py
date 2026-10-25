"""M036 native checks bind the exact three-argument successor assembler."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_successor_retains_frozen_native_execution_and_comparison_safeguards():
    import ast
    parent = ast.parse((ROOT/'scripts/run_zr_refit_checks.py').read_text(encoding='utf-8'))
    successor = ast.parse((ROOT/'scripts/run_zr_successor_checks.py').read_text(encoding='utf-8'))
    def execution_nodes(module):
        return [ast.dump(node, include_attributes=False) for node in module.body
                if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str))
                and not (isinstance(node, ast.FunctionDef)
                         and node.name in {'validate_plan', 'scored_reference'})]
    assert execution_nodes(parent) == execution_nodes(successor)


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec = importlib.util.spec_from_file_location('native_successor_checks', ROOT/'scripts/run_zr_successor_checks.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan(checker,tmp_path):
    base, components = tmp_path/'base.parquet',tmp_path/'components.parquet'
    base.write_bytes(b'fixed authorized base cache')
    components.write_bytes(b'fixed authorized selected-model component cache')
    notebook = tmp_path/'M036.ipynb'
    notebook.write_text('{"cells":[]}',encoding='utf-8')
    return dict(plan_id='refit-native-test', experiment='M036',blend_kind='zr_successor',
        script_sha256=checker.sha(checker.__file__),notebook=str(notebook),notebook_sha256=checker.sha(notebook),
        datasources={'bar1m':'authorized_bar1m'},absolute_tolerance=1e-7,
        requests=deepcopy(checker.REQUESTS),scope=dict(start=checker.SCOPE[0],end=checker.SCOPE[1],
            comparison_components=dict(base=str(base),tree=str(components),base_sha256=checker.sha(base),
                tree_sha256=checker.sha(components),start=checker.REFERENCE[0],end=checker.REFERENCE[1]),
            evaluations=[dict(case_id='M036-PRIMARY24_25',start=checker.REFERENCE[0],end=checker.REFERENCE[1],
                expected_metrics={key:1. for key in checker.METRICS})]))


def test_plan_covers_all_registered_requests_scope_and_metrics(checker,tmp_path):
    checker.validate_plan(plan(checker,tmp_path))


@pytest.mark.parametrize('change',[
    lambda p:p.update(blend_kind='tree'),
    lambda p:p.update(experiment='M035'),
    lambda p:p.update(notebook_sha256='bad'),
    lambda p:p.update(script_sha256=''),
    lambda p:p.update(absolute_tolerance=1e-6),
    lambda p:p.update(absolute_tolerance=float('nan')),
    lambda p:p.update(absolute_tolerance=True),
    lambda p:p['requests'].pop(),
    lambda p:p['requests'].reverse(),
    lambda p:p['requests'][0].update(suffix_start='2023-01-05 00:00:00'),
    lambda p:p['scope'].update(end='2025-12-29 23:59:59'),
    lambda p:p['scope'].update(start='2021-01-01T00:00:00+08:00'),
    lambda p:p['scope']['comparison_components'].update(start='2024-01-02 00:00:00'),
    lambda p:p['scope']['comparison_components'].update(end='2025-12-29 23:59:59'),
    lambda p:p['scope']['comparison_components'].update(tree_sha256='bad'),
    lambda p:p['scope'].update(evaluations=[]),
    lambda p:p['scope']['evaluations'][0]['expected_metrics'].pop('turnover'),
    lambda p:p['scope']['evaluations'][0]['expected_metrics'].update(turnover=float('inf')),
    lambda p:p['scope']['evaluations'][0].update(start='2024-01-02'),
    lambda p:p['scope']['evaluations'][0].update(end='2026-01-01'),
])
def test_incomplete_or_misaligned_plan_is_rejected(checker,tmp_path,change):
    registered = plan(checker,tmp_path)
    change(registered)
    with pytest.raises(ValueError):
        checker.validate_plan(registered)


def frame():
    return pd.DataFrame(dict(date=pd.to_datetime(['2023-12-29 10:00','2024-01-02 10:00','2025-12-30 10:00']),
        instrument=['A']*3,factor=[.1,.2,.3]))


def test_research_reference_calls_actual_two_argument_blend_and_crops_exact_dates(checker,tmp_path):
    registered = plan(checker,tmp_path)
    base, components = object(),object()
    calls=[]
    def blend_components(a,b,spec):
        assert spec == {'book':.5}
        assert a is base and b is components
        calls.append((a,b))
        return frame()
    def reader(path):
        return base if path == registered['scope']['comparison_components']['base'] else components
    result = checker.scored_reference({'blend_components':blend_components,'BLEND_SPEC':{'book':.5}},registered,reader)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(result,frame().iloc[1:])


def test_changed_research_cache_fails_before_blending(checker,tmp_path):
    registered = plan(checker,tmp_path)
    Path(registered['scope']['comparison_components']['tree']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='cache differs'):
        checker.scored_reference({},registered,lambda path:pytest.fail('cache should not be read'))


def test_compare_frames_accepts_reordered_keys_within_tolerance(checker):
    original = frame()
    other = original.iloc[::-1].copy()
    other['factor'] += 5e-8
    result = checker.compare_frames(original,other,1e-7,'test')
    assert result['rows'] == 3
    assert result['max_absolute_difference'] == pytest.approx(5e-8)


@pytest.mark.parametrize('change',[
    lambda f:f.iloc[:2],
    lambda f:pd.concat([f,f.iloc[:1]]),
    lambda f:f.assign(factor=np.nan),
    lambda f:f.assign(factor=f.factor+.001),
    lambda f:f.assign(extra=1),
    lambda f:f[['instrument','date','factor']],
    lambda f:f.assign(instrument='different'),
    lambda f:f.iloc[:0],
])
def test_key_uniqueness_schema_finiteness_and_factor_mismatches_fail(checker,change):
    with pytest.raises((ValueError,pd.errors.MergeError)):
        checker.compare_frames(frame(),change(frame()),1e-7,'native')


@pytest.mark.parametrize('changed_metric',[None,'turnover','ic_ir'])
def test_native_runner_checks_official_pool_boundaries_scored_inputs_and_all_five_metrics(checker,tmp_path,monkeypatch,changed_metric):
    registered = plan(checker,tmp_path)
    dates = pd.to_datetime(['2021-01-04 10:00','2022-01-04 10:00',
        '2023-01-03 10:00','2023-01-04 10:00','2023-01-05 10:00','2023-01-06 10:00',
        '2024-01-02 10:00','2024-02-01 10:00','2024-02-08 10:00','2024-02-23 10:00','2024-02-29 10:00',
        '2025-01-16 10:00','2025-01-27 10:00','2025-02-07 10:00','2025-02-14 10:00','2025-12-30 10:00'])
    full = pd.DataFrame(dict(date=dates,instrument=['A']*len(dates),factor=np.arange(len(dates),dtype=float)))
    main_calls, pool_calls, validation_calls, blend_calls, evaluations = [],[],[],[],[]
    def main(datasources,start,end):
        main_calls.append((start,end))
        assert datasources == registered['datasources']
        return full.loc[full.date.between(start,end)].copy()
    def query(sql,filters):
        assert sql == 'SELECT date, instrument FROM cpt_gifp_2026_instruments'
        pool_calls.append(filters['date'])
        return SimpleNamespace(df=lambda:full.loc[full.date.between(*filters['date']),['date','instrument']].copy())
    def validate_factor(actual,pool,start,end):
        validation_calls.append((start,end))
        assert list(actual.columns) == ['date','instrument','factor']
        pd.testing.assert_frame_equal(actual[['date','instrument']].reset_index(drop=True),pool.reset_index(drop=True))
        return dict(complete=True)
    def blend_components(base,components,spec):
        assert spec == {'book':.5}
        blend_calls.append((base,components))
        assert list(components.columns) == ['date','instrument','c_v2lin']
        return base.copy()
    namespace=dict(main=main,validate_factor=validate_factor,blend_components=blend_components,BLEND_SPEC={'book':.5})
    monkeypatch.setattr(checker,'load_entry',lambda path:(namespace,registered['notebook_sha256']))
    monkeypatch.setattr(checker,'peak_rss_mb',lambda:128.)
    monkeypatch.setitem(sys.modules,'dai',SimpleNamespace(query=query))
    def evaluate(factor_data,show):
        evaluations.append(factor_data)
        assert show is False
        for key in checker.METRICS:
            print(key+('=1.001' if key == changed_metric else '=1.0'))
        return object()
    monkeypatch.setitem(sys.modules,'bigmodule',SimpleNamespace(M=SimpleNamespace(gifp_eval=SimpleNamespace(v1=evaluate))))
    components = full[['date','instrument']].assign(c_v2lin=0.)
    monkeypatch.setattr(pd,'read_parquet',lambda path:full.copy() if path == registered['scope']['comparison_components']['base'] else components.copy())
    monkeypatch.chdir(tmp_path)
    registered_path = tmp_path/'checks.json'
    registered_path.write_text(json.dumps(registered),encoding='utf-8')
    if changed_metric:
        with pytest.raises(ValueError,match='differs from registered research values'):
            checker.run(registered_path)
        failed=json.loads((tmp_path/(registered['plan_id']+'.state.json')).read_text(encoding='utf-8'))
        assert failed['status'] == 'failed'
        assert failed['process_peak_rss_mb'] == 128.
        return
    checker.run(registered_path)
    state_path=tmp_path/(registered['plan_id']+'.state.json')
    state=json.loads(state_path.read_text(encoding='utf-8'))
    assert state['status'] == 'complete'
    assert len(main_calls) == 10 and len(pool_calls) == len(validation_calls) == 4
    assert len(blend_calls) == len(evaluations) == 1
    assert [entry['request_id'] for entry in state['completed']] == [item['id'] for item in checker.REQUESTS]
    assert all(check['max_absolute_difference'] == 0. for entry in state['completed'] for check in entry['checks'])
    assert state['scope']['coverage_validated'] is True
    assert state['scope']['scored_input_comparison']['max_absolute_difference'] == 0.
    assert set(state['evaluations'][0]['metrics']) == checker.METRICS
    assert state['process_peak_rss_mb'] == 128.
    checker.run(registered_path)
    assert len(main_calls) == 10
    Path(registered['notebook']).write_text('changed notebook',encoding='utf-8')
    with pytest.raises(ValueError,match='Candidate fingerprint mismatch'):
        checker.run(registered_path)
    Path(registered['notebook']).write_text('{"cells":[]}',encoding='utf-8')
    registered['selection_note']='mutated frozen plan'
    registered_path.write_text(json.dumps(registered),encoding='utf-8')
    with pytest.raises(ValueError,match='different frozen inputs'):
        checker.run(registered_path)
