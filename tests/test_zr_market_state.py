"""Causal and schema checks for the two unstandardized market-state inputs."""

import ast
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gifp_factor import zr_market_state as state


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    result=[]
    for name in ['train_zr_market_state','build_zr_market_candidate','run_zr_refit_research','build_zr_refit_candidates']:
        spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result.append(module)
    return result


def states():
    return pd.DataFrame(dict(date=pd.to_datetime(['2024-02-01 09:45','2024-02-01 10:00']),
        valid_names=[123,300],market_breadth_raw=[.25,.75],market_return_raw=[-.01,.02]))


def test_low_coverage_is_preserved_and_raw_state_not_cross_section_normalized(modules):
    trainer,*_=modules
    frame=state.validate_market_states(states())
    origins=pd.to_datetime(['2024-02-01 10:00','2024-02-01 09:45','2024-02-01 10:00'])
    aligned=state.align_market_states(frame,origins)
    old=np.arange(3*74,dtype=np.float32).reshape(3,74)
    actual=trainer.append_state_inputs(old,aligned,origins)
    np.testing.assert_array_equal(actual[:,:73],old[:,:73])
    np.testing.assert_array_equal(actual[:,75],old[:,73])
    np.testing.assert_array_equal(actual[:,73:75],np.array([[.75,.02],[.25,-.01],[.75,.02]],dtype=np.float32))
    quality=state.market_state_quality(frame)
    assert quality['below_180_sections']==1 and quality['minimum_valid_names']==30
    assert quality['valid_names_histogram']=={'123':1,'300':1}


@pytest.mark.parametrize('alter',[
    lambda f:f.assign(valid_names=[29,300]),
    lambda f:f.assign(valid_names=[301,300]),
    lambda f:f.assign(valid_names=[123.,300.]),
    lambda f:f.assign(market_return_raw=[np.nan,.02]),
    lambda f:f.assign(market_breadth_raw=[-.01,.75]),
    lambda f:f.assign(date=pd.to_datetime(['2024-02-01 09:44','2024-02-01 10:00'])),
    lambda f:pd.concat([f,f.iloc[:1]],ignore_index=True),
])
def test_invalid_states_fail_instead_of_dropping_origins(alter):
    with pytest.raises(ValueError):
        state.validate_market_states(alter(states()))


def test_missing_origin_fails_and_intraday_request_fetches_opening_context():
    with pytest.raises(ValueError,match='coverage'):
        state.align_market_states(states(),pd.to_datetime(['2024-02-01 10:15']))
    calls=[]
    def query(sql,**kwargs):
        calls.append((sql,kwargs))
        return SimpleNamespace(df=lambda:states())
    actual=state.fetch_market_states({'bar1m':'authorized'},'2024-02-01 10:00','2024-02-01 10:00',query)
    assert len(actual)==1 and actual.date.iloc[0]==pd.Timestamp('2024-02-01 10:00')
    assert calls[0][1]['filters']['date']==['2024-02-01 00:00:00','2024-02-01 23:59:59']
    assert 'FROM authorized' in calls[0][0]


def test_actual_sql_obeys_prefix_opening_window_closing_exclusion_and_pool():
    duckdb=pytest.importorskip('duckdb')
    con=duckdb.connect()
    bars=pd.DataFrame([
        ['2024-02-01 09:31',1,100.,100.],['2024-02-01 09:45',1,101.,110.],
        ['2024-02-01 10:00',1,110.,120.],['2024-02-01 11:29',1,120.,130.],
        ['2024-02-01 11:30',1,999.,9999.],['2024-02-01 14:59',1,130.,140.],
        ['2024-02-01 15:00',1,999.,9999.],
        ['2024-02-01 09:46',2,50.,500.], # no causal first-window opening
        ['2024-02-01 09:31',3,100.,100.],['2024-02-01 09:45',3,100.,10.],
    ],columns=['date','instrument_id','open','close'])
    bars.date=pd.to_datetime(bars.date)
    all_instruments=pd.DataFrame(dict(instrument_id=[1,2,3],instrument=['A','B','C']))
    pool=pd.DataFrame([(pd.Timestamp('2024-02-01 '+t),i) for t in ['09:45','10:00','11:30','15:00'] for i in ['A','B']],columns=['date','instrument'])
    con.register('bars',bars);con.register('all_instruments',all_instruments);con.register('pool',pool)
    sql=state.market_state_sql('bars','pool')
    first=con.execute(sql).df()
    assert list(first.valid_names)==[1,1,1,1]
    np.testing.assert_allclose(first.market_return_raw,np.log([1.1,1.2,1.3,1.4]))
    # Editing future prices and adding a later opening must not change 09:45.
    changed=bars.copy();changed.loc[changed.date.gt(pd.Timestamp('2024-02-01 09:45')),['open','close']]=1e9
    con.unregister('bars');con.register('bars',changed)
    after=con.execute(sql).df()
    pd.testing.assert_frame_equal(first.iloc[:1],after.iloc[:1])


def test_m045_keeps_frozen_common_feature_contract_and_shared_runner_state_path(modules):
    _,builder,runner,refit_builder=modules
    source=refit_builder.code(ROOT/'notebooks/candidates/M041/factor.ipynb')
    old=refit_builder.function(source,'refit_components_main')
    injected=builder.inject_market_components(source)
    modified=source.replace(old,injected,1)
    full=refit_builder.code(ROOT/'notebooks/candidates/M036/factor.ipynb')
    runner.verify_common_feature_source(modified,full)
    derived=runner.derive_shared_component_source(modified,['M045'])
    # The derivative must keep the real new state query, alignment and raw branch.
    compute=next(n for n in ast.parse(derived).body[0].body if isinstance(n,ast.FunctionDef) and n.name=='compute')
    calls={n.func.id for n in ast.walk(compute) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
    assert {'fetch_market_states','align_market_states'}<=calls
    z=next(n.value for n in compute.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='refit_Z' for t in n.targets))
    assert isinstance(z.value,ast.IfExp)
    assert 'np.repeat(refit_raw_states' in ast.unparse(z.value.body)
    assert 'zscore' not in ast.unparse(z.value.body)
    assert 'zscore(refit_B[name])' in ast.unparse(z.value.orelse)


@pytest.fixture
def model_export(tmp_path,modules):
    _,builder,*_=modules
    baseline_path=ROOT/'experiments/zr-v2-clipped-fit-20261025-cd/parameters.json'
    baseline=json.loads(baseline_path.read_text(encoding='utf-8'))
    model=copy.deepcopy(baseline)
    model['features']+=state.STATE_FIELDS
    for seal in model['seals']:
        seal['linear'].update({name:[0.]*16 for name in state.STATE_FIELDS})
        for tree in seal['trees']:
            tree['feat']=[75 if feature==73 else feature for feature in tree['feat']]
    model['provenance']=dict(baseline_model_sha256=builder.sha(baseline_path),
        causal_training=baseline['provenance'],baseline_trainer_sha256=baseline['provenance']['script_sha256'],
        market_helper_sha256=builder.sha(ROOT/'src/gifp_factor/zr_market_state.py'),
        raw_state_features=state.STATE_FIELDS,state_normalization='raw float32; bypass stock cross-sectional zscore',
        linear_component='original73 copied exactly; both raw state coefficients fixed zero',
        state_month_quality=[dict(month=month.strftime('%Y%m')) for month in pd.date_range('2021-01-01','2025-12-01',freq='MS')])
    path=tmp_path/'synthetic-parameters.json'
    def write():
        path.write_text(json.dumps(model),encoding='utf-8')
        return path,builder.sha(path),baseline_path,builder.sha(baseline_path)
    return model,write


def test_builder_embeds_complete_helper_and_preserves_outer_ensemble(modules,model_export,monkeypatch):
    _,builder,runner,refit_builder=modules
    model,write=model_export
    model['params']['num_threads']=2
    registered=write()
    captured=[]
    monkeypatch.setattr(builder,'write_notebook',lambda *args:captured.append(args))
    builder.build(*registered)
    identity,title,source,metadata=captured[0]
    assert identity=='M045' and metadata['refit_feature_count']==75
    assert metadata['child_weights']=={'full_v3':1.,'M008':1.,'refit_v2':1.5}
    namespace={'__name__':'synthetic_not_run'}
    exec(compile(source,'<synthetic market notebook>','exec'),namespace)
    decoded=namespace['load_refit_payload'](namespace['REFIT_PAYLOAD'])
    assert decoded['features'][-2:]==state.STATE_FIELDS
    assert callable(namespace['fetch_market_states'])
    runner.verify_common_feature_source(source,refit_builder.code(ROOT/'notebooks/candidates/M036/factor.ipynb'))
    assert 'align_market_states' in runner.derive_shared_component_source(source,['M045'])


@pytest.mark.parametrize('mutation',[
    lambda m:m.update(status='training'),
    lambda m:m['seals'][0]['linear']['market_return_raw'].__setitem__(0,.1),
    lambda m:m['seals'][0]['linear'][m['features'][0]].__setitem__(0,123.),
    lambda m:m['seals'][0].update(available_from='2024-01-01 00:00:00'),
    lambda m:m['provenance'].update(state_month_quality=[]),
])
def test_builder_refuses_partial_or_changed_training_evidence(modules,model_export,mutation):
    _,builder,*_=modules
    model,write=model_export
    mutation(model)
    path,hash_,baseline,baseline_hash=write()
    with pytest.raises(ValueError):
        builder.validate_market_model(path,hash_,baseline,baseline_hash,builder.sha(ROOT/'src/gifp_factor/zr_market_state.py'))
