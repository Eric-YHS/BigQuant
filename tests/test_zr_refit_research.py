"""Check shared research reconstruction against independent candidate inference."""

import ast
import base64
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zlib

import numpy as np
import pandas as pd
import pytest

import gifp_factor.zr_refit as inference


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    def load(name, filename):
        spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return (load('refit_research_tested', 'run_zr_refit_research.py'),
            load('refit_builder_for_research', 'build_zr_refit_candidates.py'))


def payload(features, tree_feature=0, scale=1.):
    records = []
    for year in [2024, 2025, 2026]:
        records.append(dict(seal=year,
            linear={name: [scale*(i+1)/10000]*16 for i, name in enumerate(features)},
            trees=[dict(feat=[tree_feature], thr=[.1], left=[-1], right=[-2], leaf=[-.5*scale, .7*scale])]))
    return dict(features=features, seals=records)


def template(builder, registered):
    full = builder.code(ROOT/'notebooks/candidates/M036/factor.ipynb')
    tree = builder.inject_refit_components(full)
    marker = '\n\n_base_main = main\n\n'
    return full.split(marker)[0]+marker+'\nREFIT_PAYLOAD = '+repr(registered)+'\n\n'+tree, full


def encode(value):
    return base64.b64encode(zlib.compress(json.dumps(value).encode())).decode()


def feature_names():
    nb = json.loads((ROOT/'team_factors/zr_v2_linear_gbdt/factor.ipynb').read_text(encoding='utf-8'))
    text = '\n'.join(''.join(cell['source']) for cell in nb['cells'] if cell['cell_type']=='code')
    main = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name=='main')
    return ast.literal_eval(next(node.value for node in main.body if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id=='FEATURES'))


def test_common_feature_contract_rejects_changed_normalization_or_query(modules):
    runner, builder = modules
    text, full = template(builder, 'placeholder')
    runner.verify_common_feature_source(text, full)
    for changed in [text.replace('LOOKBACK_DAYS = 60', 'LOOKBACK_DAYS = 61', 1),
                    text.replace('s = np.nanstd(F, axis=1, keepdims=True)',
                                 's = np.nanstd(F, axis=1, keepdims=True, ddof=1)', 1)]:
        with pytest.raises(ValueError, match='changed'):
            runner.verify_common_feature_source(changed, full)


def test_payload_is_the_only_permitted_candidate_code_difference(modules):
    runner, builder = modules
    first, _ = template(builder, 'a')
    second, _ = template(builder, 'b')
    assert runner.code_without_payload(first) == runner.code_without_payload(second)
    assert runner.code_without_payload(first) != runner.code_without_payload(second+'\nOTHER_FEATURE = 1')


def synthetic_slots(text):
    tree = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name=='refit_components_main')
    factory = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name=='base_series')
    columns = {node.value for node in ast.walk(factory) if isinstance(node, ast.Constant)
               and isinstance(node.value, str) and node.value and node.value.isidentifier()}
    columns.discard('auc_c')
    columns |= {f'cl{k}' for k in range(11)} | {f'am{k}' for k in range(5)} | {f'ob{k}' for k in range(5)} | {f'bs{k}' for k in range(3)}
    columns |= {'dn_l5','a_l5','dn','a','c_slot','adj_slot'}
    days = pd.bdate_range('2024-01-22', '2024-02-01')
    hm = ['0945','1000','1015','1030','1045','1100','1115','1130','1315','1330','1345','1400','1415','1430','1445','1500']
    slots = pd.DatetimeIndex([day+pd.Timedelta(hours=int(hour[:2]),minutes=int(hour[2:])) for day in days for hour in hm])
    frame = pd.DataFrame({'slot': np.repeat(slots,4), 'instrument': ['A','B','C','D']*len(slots)})
    frame['td'] = frame.slot.dt.normalize()
    time_index = np.repeat(np.arange(len(slots)),4)
    stock_index = np.tile(np.arange(4),len(slots))
    numeric = {name: 2.+.01*index+.02*stock_index+.001*time_index+.0003*(index%7)*stock_index**2
               for index,name in enumerate(sorted(columns-set(frame)))}
    frame = pd.concat([frame,pd.DataFrame(numeric)],axis=1)
    return frame


@pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')
@pytest.mark.filterwarnings('ignore:Degrees of freedom <= 0 for slice:RuntimeWarning')
def test_one_shared_reconstruction_matches_each_independent_refit_and_fragment(modules, monkeypatch):
    runner,builder = modules
    names = feature_names()
    payloads = {'M041':payload(names), 'M042':payload(names,scale=.4),
                'M043':payload(names+['frag_l5'],tree_feature=73,scale=.7)}
    text,_ = template(builder,encode(payloads['M041']))
    native = ast.get_source_segment(text,runner.function(text,'refit_components_main'))
    frame = synthetic_slots(text)
    pool = frame[['slot','instrument']].rename(columns={'slot':'date'})
    calls=[]
    def query(sql, **kwargs):
        calls.append(sql)
        result=pool if sql.strip().startswith('SELECT date, instrument') else frame
        return SimpleNamespace(df=lambda:result.copy())
    monkeypatch.setitem(sys.modules,'dai',SimpleNamespace(query=query))
    shared = runner.derive_shared_component_source(text,list(payloads))
    namespace={**vars(inference),'__name__':'synthetic_shared','MULTI_REFIT_PAYLOADS':payloads}
    exec(compile(shared,'<shared feature reconstruction>','exec'),namespace)
    original_pool = frame.copy()
    output=namespace['shared_refit_components_main']({'bar1m':'authorized'},'2024-02-01','2024-02-01')
    shared_query_count=len(calls)
    assert len(output)==16*4
    # Only the training-normalized refit map executes in the derived function.
    compute=next(node for node in ast.parse(shared).body[0].body if isinstance(node,ast.FunctionDef) and node.name=='compute')
    executed_factory_calls=[node for node in compute.body if isinstance(node,ast.Assign)
        and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='base_series']
    assert len(executed_factory_calls)==1
    for identity,item in payloads.items():
        separate={**vars(inference),'__name__':'synthetic_independent','REFIT_PAYLOAD':encode(item)}
        exec(compile(native,'<independent candidate>','exec'),separate)
        count=len(calls)
        actual=separate['refit_components_main']({'bar1m':'authorized'},'2024-02-01','2024-02-01')
        assert len(calls)-count==shared_query_count
        pd.testing.assert_frame_equal(output[['date','instrument']],actual[['date','instrument']])
        np.testing.assert_array_equal(output['c_'+identity+'lin'],actual.c_v2lin)
        np.testing.assert_array_equal(output['c_'+identity+'gb'],actual.c_v2gb)
    pd.testing.assert_frame_equal(frame,original_pool)


def test_metric_parser_rejects_partial_and_nonfinite_official_results(modules):
    runner,_ = modules
    valid='ic_mean=.03 ic_ir=.6 sharpe_ratio=20 turnover=.7 max_drawdown=.1'
    assert set(runner.parse_metrics(valid))==runner.METRICS
    for log in [valid.replace(' turnover=.7',''),valid.replace('sharpe_ratio=20','sharpe_ratio=1e999')]:
        with pytest.raises(ValueError):
            runner.parse_metrics(log)


def test_primary_first_schedule_exposes_all_six_candidates_before_half_years(modules):
    runner,_ = modules
    candidates = ['M041','M042','M043','M044','M008','M036']
    windows = [dict(id='H2024_1',start='2024-01-01',end='2024-06-30'),
               dict(id='PRIMARY24_25',start='2024-01-01',end='2025-12-30'),
               dict(id='H2024_2',start='2024-07-01',end='2024-12-31'),
               dict(id='H2025_1',start='2025-01-01',end='2025-06-30'),
               dict(id='H2025_2',start='2025-07-01',end='2025-12-30')]
    plan = dict(primary_first=True,windows=windows,
                calculation_window={'start':'2024-01-01','end':'2025-12-30'})
    schedule = [(identity,window['id']) for phase in runner.evaluation_phases(plan)
                for identity in candidates for window in phase]
    assert schedule[:6] == [(identity,'PRIMARY24_25') for identity in candidates]
    expected = {(identity,window['id']) for identity in candidates for window in windows}
    assert len(schedule) == len(set(schedule)) == len(expected) == 30
    assert set(schedule) == expected
    plan['primary_first'] = False
    assert runner.evaluation_phases(plan) == [windows]
    # Registered completed cases can be skipped without losing or repeating work.
    completed = set(schedule[:2])
    assert len([case for case in schedule if case not in completed]) == 28
