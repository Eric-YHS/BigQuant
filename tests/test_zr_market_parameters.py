"""Independently check market-state models, causal samples and monthly evidence."""

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path

import pytest

from test_zr_refit_import import project,fixture_model,import_fixture,write_json

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def market_model(project,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('market_parameter_import_tested',ROOT/'scripts/import_zr_market_parameters.py')
    imp=importlib.util.module_from_spec(spec);spec.loader.exec_module(imp)
    monkeypatch.setattr(imp,'ROOT',project)
    baseline,baseline_plan,baseline_trainer=fixture_model(project)
    import_fixture(project,baseline,baseline_plan,baseline_trainer)
    baseline_path=project/'experiments/test-baseline/parameters.json'
    trainer=ROOT/'scripts/train_zr_market_state.py'
    helper=ROOT/'src/gifp_factor/zr_market_state.py'
    (project/'scripts'/trainer.name).write_bytes(trainer.read_bytes())
    (project/'src/gifp_factor').mkdir(parents=True)
    (project/'src/gifp_factor'/helper.name).write_bytes(helper.read_bytes())
    plan=dict(plan_id='test-market-fit',script_sha256=imp.sha(trainer),
        market_helper=dict(path=helper.name,sha256=imp.sha(helper)),
        baseline_model=dict(path='baseline.json',sha256=imp.sha(baseline_path)),
        baseline_trainer=dict(path=baseline_trainer,sha256=baseline['provenance']['script_sha256']),
        cache_sha256={key:hashlib.sha256(key.encode()).hexdigest() for key in ['x','y','origins','endpoints','risk_dates']},
        cache_manifest_sha256=hashlib.sha256(imp.json_bytes(baseline['provenance'])).hexdigest(),
        num_threads=2,start='2021-01-01',end='2025-12-31',
        datasources=dict(bar1m='authorized',instruments='cpt_gifp_2026_instruments'),
        sql_check=dict(start='2022-11-14',end='2022-11-18'))
    plan_path=write_json(project/'configs/market.json',plan)
    folder=project/'experiments/test-market-fit/source';folder.mkdir(parents=True)
    (folder/plan_path.name).write_bytes(plan_path.read_bytes())
    for source in [trainer,helper]:(folder/source.name).write_bytes(source.read_bytes())
    from gifp_factor.zr_market_state import market_state_sql
    context=dict(plan_sha256=imp.sha(plan_path),script_sha256=plan['script_sha256'],helper_sha256=plan['market_helper']['sha256'],
        datasources=plan['datasources'],state_sql_sha256=hashlib.sha256(market_state_sql('authorized').encode()).hexdigest(),
        start=plan['start'],end=plan['end'])
    def quality(start,end,sections=16):
        return dict(sections=sections,start=start,end=end,min_valid_names=300,max_valid_names=300,
            below_180_sections=0,valid_names_histogram={'300':sections},minimum_valid_names=30,
            columns=['date','valid_names',*imp.STATE_FIELDS],feature_names=imp.STATE_FIELDS,
            storage='float32 raw states; no cross-sectional standardization')
    short=dict(status='complete',context=context,range=plan['sql_check'],states_sha256='a'*64,
        quality=quality('2022-11-14 09:45:00','2022-11-18 15:00:00',80))
    short['quality'].update(min_valid_names=123,below_180_sections=1,valid_names_histogram={'123':1,'300':79})
    write_json(folder.parent/'sql-check.json',short)
    months=[dict(month=f'{year}{month:02d}',sha256=hashlib.sha256(f'{year}{month}'.encode()).hexdigest(),
        quality=quality(f'{year}-{month:02d}-01 09:45:00',f'{year}-{month:02d}-01 15:00:00'))
        for year in range(2021,2026) for month in range(1,13)]
    manifest=dict(context=context,months={item['month']:{key:item[key] for key in ['sha256','quality']} for item in months})
    provenance=dict(plan_sha256=imp.sha(plan_path),script_sha256=plan['script_sha256'],
        market_helper_sha256=plan['market_helper']['sha256'],baseline_model_sha256=plan['baseline_model']['sha256'],
        baseline_trainer_sha256=plan['baseline_trainer']['sha256'],causal_training=baseline['provenance'],
        cache_sha256=plan['cache_sha256'],cache_manifest_sha256=plan['cache_manifest_sha256'],state_context=context,
        raw_state_features=imp.STATE_FIELDS,state_normalization='raw float32; bypass stock cross-sectional zscore',
        linear_component='original73 copied exactly; both raw state coefficients fixed zero',
        state_lookup='origin timestamp; no label or endpoint used to construct states',
        state_manifest_sha256=hashlib.sha256(imp.json_bytes(manifest)).hexdigest(),state_month_quality=months,
        extended_x_sha256='b'*64)
    model=deepcopy(baseline)
    model.update(plan_id=plan['plan_id'],features=baseline['features']+imp.STATE_FIELDS,provenance=provenance)
    model['params']['num_threads']=2
    for record in model['seals']:record['linear'].update({key:[0.]*16 for key in imp.STATE_FIELDS})
    state=dict(plan_id=plan['plan_id'],status='complete',context=context,months=deepcopy(months),
        completed_seals=[{key:value for key,value in record.items() if key not in {'linear','trees'}} for record in model['seals']])
    return dict(imp=imp,root=project,model=model,state=state,plan=plan,plan_path=plan_path,
        baseline=baseline,baseline_path=baseline_path,context=context)


def validate(d):
    return d['imp'].validate_parameters(d['model'],d['state'],d['plan'],d['imp'].sha(d['plan_path']),d['baseline'],d['context'])


def test_full_independent_import_keeps_exact_model_bytes_and_registered_two_threads(market_model):
    d=market_model;imp=d['imp']
    model=write_json(d['root']/'downloaded.json',d['model']);state=write_json(d['root']/'downloaded-state.json',d['state'])
    summary=imp.import_parameters(model,imp.sha(model),state,d['plan_path'],d['baseline_path'])
    target=d['root']/'experiments/test-market-fit'
    assert (target/'parameters.json').read_bytes()==model.read_bytes()
    assert summary['params']['num_threads']==2 and summary['state_quality_months']==60
    assert summary['feature_count']==75 and len(summary['seals'])==3
    assert imp.import_parameters(model,imp.sha(model),state,d['plan_path'],d['baseline_path'])==summary


@pytest.mark.parametrize('change',[
    lambda d:d['model']['params'].update(num_threads=4),
    lambda d:d['model']['params'].update(num_leaves=31),
    lambda d:d['model']['seals'][0]['linear']['feature_0'].__setitem__(0,.9),
    lambda d:d['model']['seals'][0]['linear']['market_breadth_raw'].__setitem__(0,.1),
    lambda d:d['model']['seals'][0].update(latest_endpoint='2024-01-01'),
    lambda d:d['model']['seals'][0]['trees'][0]['feat'].__setitem__(0,76),
    lambda d:d['model']['seals'][0]['trees'][0]['left'].__setitem__(0,0),
    lambda d:d['model']['seals'][0].update(tree_export_max_absolute_difference=1e-6),
    lambda d:d['model']['provenance'].update(state_normalization='cross sectional'),
    lambda d:d['model']['provenance'].update(extended_x_sha256='bad'),
    lambda d:d['model']['provenance']['state_month_quality'].pop(),
    lambda d:d['model']['provenance']['state_month_quality'].reverse(),
    lambda d:d['model']['provenance']['state_month_quality'][0]['quality'].update(below_180_sections=1),
    lambda d:d['model']['provenance']['state_month_quality'][0]['quality'].update(minimum_valid_names=20),
    lambda d:d['model']['provenance']['state_month_quality'][0]['quality'].update(start='2022-01-01 09:45:00'),
    lambda d:d['model']['provenance']['state_month_quality'][0]['quality']['valid_names_histogram'].update({'29':1}),
    lambda d:d['model']['provenance'].update(state_manifest_sha256='0'*64),
    lambda d:d['state'].update(status='training'),
    lambda d:d['state']['completed_seals'][0].update(training_rows=99),
    lambda d:d['state']['months'].pop(),
])
def test_rejects_model_causality_linear_month_state_or_tree_drift(market_model,change):
    change(market_model)
    with pytest.raises(ValueError):validate(market_model)


def test_download_hash_is_required_before_acceptance(market_model):
    d=market_model;imp=d['imp']
    model=write_json(d['root']/'downloaded.json',d['model']);state=write_json(d['root']/'state.json',d['state'])
    with pytest.raises(ValueError,match='independently captured exact SHA256'):
        imp.import_parameters(model,'0'*64,state,d['plan_path'],d['baseline_path'])


def test_short_sql_context_must_match_frozen_training_plan(market_model):
    d=market_model;imp=d['imp']
    model=write_json(d['root']/'downloaded.json',d['model']);state=write_json(d['root']/'state.json',d['state'])
    path=d['root']/'experiments/test-market-fit/sql-check.json'
    short=imp.read(path);short['context']['state_sql_sha256']='0'*64;write_json(path,short)
    with pytest.raises(ValueError,match='short SQL check differs'):
        imp.import_parameters(model,imp.sha(model),state,d['plan_path'],d['baseline_path'])
