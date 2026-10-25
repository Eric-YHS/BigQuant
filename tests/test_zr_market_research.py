"""Exercise the independent exact-AST market research adapter."""

import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    import run_zr_market_research as market
    import build_zr_refit_candidates as refit
    import build_zr_market_candidate as builder
    return market,refit,builder


def market_template(market,refit,builder):
    full = refit.code(ROOT/'notebooks/candidates/M036/factor.ipynb')
    parent_tree = refit.inject_refit_components(full)
    expected = builder.inject_market_components(parent_tree)
    helper = (ROOT/'src/gifp_factor/zr_market_state.py').read_text(encoding='utf-8')
    embedded = '\n\n'.join(ast.get_source_segment(helper,n) for n in ast.parse(helper).body
                           if isinstance(n,(ast.Import,ast.Assign,ast.FunctionDef)))
    prefix = full.split('\n\n_base_main = main\n\n')[0]+'\n\n_base_main = main\n\n'
    return prefix+embedded+'\n\n'+expected,full


def test_exact_market_ast_and_embedded_helper_gate_accepts_only_declared_extension(modules):
    market,refit,builder = modules
    text,full = market_template(*modules)
    paths = [ROOT/'src/gifp_factor/zr_market_state.py',ROOT/'scripts/build_zr_market_candidate.py',
             ROOT/'scripts/build_zr_refit_candidates.py']
    market.verify_market_extension(text,full,*paths)
    for changed in [text.replace('LOOKBACK_DAYS = 60','LOOKBACK_DAYS = 61',1),
                    text.replace("NOT IN ('1130','1500')","NOT IN ('1130')",1),
                    text.replace("min_names=180","min_names=179",1) if 'min_names=180' in text
                    else text.replace('min_names=30','min_names=29',1)]:
        with pytest.raises(ValueError,match='differs|changed'):
            market.verify_market_extension(changed,full,*paths)


def test_derive_is_exactly_frozen_runner_transform_and_rejects_other_experiments(modules):
    market,refit,builder = modules
    text,_ = market_template(*modules)
    assert market.derive_shared_component_source(text,['M045']) == market.legacy.derive_shared_component_source(text,['M045'])
    with pytest.raises(ValueError,match='only M045'):
        market.derive_shared_component_source(text,['M041','M045'])


def test_dependency_registration_and_control_plan_use_no_unfinished_result_hash(modules,tmp_path,monkeypatch):
    market,_,_ = modules
    monkeypatch.chdir(tmp_path)
    windows = [dict(id=str(i),start='2024-01-01',end='2025-12-30') for i in range(5)]
    parent = dict(plan_id='zr-refit-models-20261025-ch',calculation_window={'start':'2024-01-01','end':'2025-12-30'},windows=windows)
    for name in market.DEPENDENCIES:
        Path(name).write_text(json.dumps(parent) if name=='zr_refit_research_plan.json' else 'fixed dependency',encoding='utf-8')
    plan = dict(dependency_sha256={name:market.legacy.sha(name) for name in market.DEPENDENCIES},
        control_reference=dict(plan_id=parent['plan_id'],plan_sha256=market.legacy.sha('zr_refit_research_plan.json'),
                               candidates=['M041','M008','M036']),
        variants=['M045'],candidates=['M045'],component_entry='M045',
        notebooks={'M045':{},'M008':{},'M036':{}},parameters={'M045':{}},
        calculation_window=parent['calculation_window'],windows=windows)
    market.verify_dependencies(plan)
    Path('zr_market_state.py').write_text('changed dependency',encoding='utf-8')
    with pytest.raises(ValueError,match='dependency differs'):
        market.verify_dependencies(plan)


def test_wrapper_preserves_frozen_runner_bytecode_and_binds_new_script_fingerprint(modules,monkeypatch):
    market,_,_ = modules
    original = market.legacy.run
    def tiny(plan):
        return (__file__,validate_inputs,derive_shared_component_source,plan)
    monkeypatch.setattr(market.legacy,'run',tiny)
    result = market.run('registered-plan.json')
    assert result==(market.__file__,market.validate_inputs,market.derive_shared_component_source,'registered-plan.json')
    assert original.__code__ is not tiny.__code__


@pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')
@pytest.mark.filterwarnings('ignore:Degrees of freedom <= 0 for slice:RuntimeWarning')
def test_market_shared_component_output_matches_independent_candidate(modules,monkeypatch):
    market,refit,builder = modules
    text,_ = market_template(*modules)
    # Reuse the exact synthetic aggregate schema in the independent CH tests.
    spec = importlib.util.spec_from_file_location('market_synthetic_source',ROOT/'tests/test_zr_refit_research.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    from gifp_factor import zr_refit as inference
    state_spec = importlib.util.spec_from_file_location('market_state_test_dependency',ROOT/'src/gifp_factor/zr_market_state.py')
    state = importlib.util.module_from_spec(state_spec)
    state_spec.loader.exec_module(state)
    frame = helper.synthetic_slots(text)
    pool = frame[['slot','instrument']].rename(columns={'slot':'date'})
    features = helper.feature_names()+list(state.STATE_FIELDS)
    payload = helper.payload(features,tree_feature=73)
    # State-conditioned nonlinear cross-section: wrong state alignment can flip
    # which per-stock split controls the output rather than only add a constant.
    for model in payload['seals']:
        model['trees'] = [dict(feat=[73,0,1],thr=[.5,0.,0.],left=[1,-1,-3],
                               right=[2,-2,-4],leaf=[-1.,1.,2.,-2.])]
    native = ast.get_source_segment(text,market.legacy.function(text,'refit_components_main'))
    calls = []
    def query(sql,**kwargs):
        calls.append(sql)
        result = pool if sql.strip().startswith('SELECT date, instrument') else frame
        return SimpleNamespace(df=lambda:result.copy())
    monkeypatch.setitem(sys.modules,'dai',SimpleNamespace(query=query))
    unique = pd.DatetimeIndex(frame.slot.unique())
    values = pd.DataFrame({'date':unique,'valid_names':np.full(len(unique),300,dtype=int),
                          'market_breadth_raw':np.where(np.arange(len(unique))%2,.7,.3),
                          'market_return_raw':np.linspace(-.02,.02,len(unique))})
    common = {**vars(inference),**vars(state),'_bounds':inference._bounds,
              'fetch_market_states':lambda *a,**k:values.copy()}
    independent = dict(common,REFIT_PAYLOAD=helper.encode(payload))
    exec(compile(native,'independent market candidate','exec'),independent)
    expected = independent['refit_components_main']({'bar1m':'authorized'},'2024-02-01','2024-02-01')
    shared = dict(common,MULTI_REFIT_PAYLOADS={'M045':payload})
    exec(compile(market.derive_shared_component_source(text,['M045']),'shared market candidate','exec'),shared)
    actual = shared['shared_refit_components_main']({'bar1m':'authorized'},'2024-02-01','2024-02-01')
    pd.testing.assert_frame_equal(actual[['date','instrument']],expected[['date','instrument']])
    np.testing.assert_array_equal(actual.c_M045lin,expected.c_v2lin)
    np.testing.assert_array_equal(actual.c_M045gb,expected.c_v2gb)
