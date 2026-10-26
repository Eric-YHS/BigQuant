"""Frozen DW reuse, official metric completeness and complete native gates."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]


def module(monkeypatch,name):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def research_fixture(m,tmp_path):
    folder=ROOT/'experiments/early-coverage-m055-20261026-dw'
    plan=json.loads((ROOT/'configs/early_coverage_m055_plan.json').read_text())
    for key,path in [('plan',ROOT/'configs/early_coverage_m055_plan.json'),('state',folder/'state.json'),('results',folder/'results.json')]:
        shutil.copyfile(path,tmp_path/('dw_'+key+'.json'))
    for name in plan['sources']:shutil.copyfile(ROOT/'scripts'/name,tmp_path/name)
    provenance=dict(cache_context=dict(exposure_lag_market_days=2),cache_manifest_sha256='6a0b1e8b8fbc2ecda7fac83ed7e636e5d930d3841d09a4d0d92511cab76b2a9b')
    rank=dict(plan_id='zr-full135-early-rank-20261026-ei',parameters_sha256='1'*64,provenance=provenance)
    metadata=dict(rank_training_plan_id=rank['plan_id'],rank_parameters_sha256=rank['parameters_sha256'],
        rank_training_provenance=provenance,parent_notebook_sha256=m.CONTROL_NOTEBOOK_SHA,replacement_heads=[[2022,'gb'],[2023,'gb']])
    (tmp_path/'M059.ipynb').write_text(json.dumps(dict(metadata=dict(gifp=metadata))))
    plan.update(plan_id='early-rank-m059-20261026-ek',candidate='M059',
        control_notebook=deepcopy(plan['candidate_notebook']),candidate_notebook=dict(file='M059.ipynb',sha256='2'*64),
        control_factor=dict(file='early-coverage-m055-20261026-dw-M055-factor.parquet',sha256=m.CONTROL_SHA),
        control_evidence={k:dict(file='dw_'+k+'.json',sha256=v) for k,v in m.DW_HASHES.items()},rank_training=rank)
    plan['base_cache']['sha256']=m.BASE_SHA
    return plan


def test_dw_fingerprints_cache_lineage_and_maturity_are_bound(monkeypatch,tmp_path):
    m=module(monkeypatch,'run_early_rank_research');plan=research_fixture(m,tmp_path)
    assert m.verify_evidence(plan,tmp_path)['status']=='complete'
    for mutation in ['control','base','lag','parent','dw']:
        bad=deepcopy(plan)
        if mutation=='control':bad['control_factor']['sha256']='0'*64
        elif mutation=='base':bad['base_cache']['sha256']='0'*64
        elif mutation=='lag':bad['rank_training']['provenance']['cache_context']['exposure_lag_market_days']=1
        elif mutation=='parent':bad['control_notebook']['sha256']='0'*64
        else:bad['control_evidence']['state']['sha256']='0'*64
        with pytest.raises(ValueError):m.verify_evidence(bad,tmp_path)
    (tmp_path/'dw_state.json').write_text('{}')
    with pytest.raises(ValueError,match='DW evidence'):m.verify_evidence(plan,tmp_path)


def test_strong_control_and_candidate_need_all_ten_actual_official_records(monkeypatch,tmp_path):
    runner=module(monkeypatch,'run_early_rank_research');plan=research_fixture(runner,tmp_path)
    importer=module(monkeypatch,'import_early_rank_research')
    state=json.loads((ROOT/'experiments/early-coverage-m055-20261026-dw/state.json').read_text())
    state['plan_id']=plan['plan_id'];state['control_cache_reused']=True
    state['control_evidence']=plan['control_evidence'];state['rank_training']=plan['rank_training']
    control=deepcopy(state['factor_caches']['M055']);candidate=deepcopy(control)
    candidate.update(notebook_sha256=plan['candidate_notebook']['sha256'],sha256='3'*64,file='candidate.parquet')
    for item in [control,candidate]:item['base_cache']=plan['base_cache']
    state['factor_caches']=dict(M055=control,M059=candidate)
    records=[r for r in state['completed'] if r['experiment']=='M055']
    candidates=[]
    for r in records:
        r=deepcopy(r);r.update(case_id=r['case_id'].replace('M055','M059'),experiment='M059',notebook_sha256=plan['candidate_notebook']['sha256']);candidates.append(r)
    state['completed']=records+candidates
    importer.validate(state,plan)
    missing=deepcopy(state);missing['completed'].pop()
    with pytest.raises(ValueError,match='comparisons'):importer.validate(missing,plan)
    missing=deepcopy(state);missing['completed'][0]['metrics'].pop('turnover')
    with pytest.raises(ValueError,match='five actual'):importer.validate(missing,plan)
    changed=deepcopy(state);changed['factor_caches']['M055']['sha256']='0'*64
    with pytest.raises(ValueError,match='lineage'):importer.validate(changed,plan)


def native_plan(m):
    metrics=dict(ic_mean=.03,ic_ir=.6,sharpe_ratio=20.,turnover=.7,max_drawdown=.1)
    return dict(dependency_sha256=m.DEPENDENCY_SHA256,rank_dependency_sha256=m.RANK_DEPENDENCY_SHA256,
        blend_kind='full135_successor',experiment='M059',script_sha256='1'*64,notebook_sha256='2'*64,
        requests=deepcopy(m.REQUESTS),datasources=dict(bar1m='authorized_bars'),absolute_tolerance=1e-7,
        scope=dict(start=m.SCOPE[0],end=m.SCOPE[1],comparison_components=dict(start=m.REFERENCE[0],end=m.REFERENCE[1],
            factor='scored.parquet',factor_sha256='3'*64,research_plan='research.json',research_plan_sha256='4'*64,
            research_state='research.state.json',research_state_sha256='5'*64),
            late_control=dict(start='2024-02-01 00:00:00',end=m.SCOPE[1],factor='late.parquet',
                factor_sha256='83bddbbb59a41e0f6b204a483a563348ac014460079a31a18845982a22c808bd',
                notebook='M036.ipynb',notebook_sha256='73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757'),
            evaluations=[dict(case_id='M059-PRIMARY22_23',start=m.REFERENCE[0],end=m.REFERENCE[1],expected_metrics=metrics)]))


def test_native_retains_three_requests_full_scope_reference_and_late_control(monkeypatch):
    m=module(monkeypatch,'run_early_rank_checks');plan=native_plan(m);m.validate_plan(plan)
    assert 'compare_late_control' in m.run.__code__.co_names
    for mutation in ['whitelist','request','scope','reference','late','metric','dependency']:
        bad=deepcopy(plan)
        if mutation=='whitelist':bad['experiment']='M055'
        elif mutation=='request':bad['requests'].pop()
        elif mutation=='scope':bad['scope']['start']='2022-01-01 00:00:00'
        elif mutation=='reference':bad['scope']['comparison_components']['start']='2023-01-01 00:00:00'
        elif mutation=='late':bad['scope']['late_control']['factor_sha256']='0'*64
        elif mutation=='metric':bad['scope']['evaluations'][0]['expected_metrics'].pop('ic_mean')
        else:bad['rank_dependency_sha256']={}
        with pytest.raises(ValueError):m.validate_plan(bad)


def test_native_late_comparison_checks_19376_sections_and_values(monkeypatch):
    m=module(monkeypatch,'run_early_rank_checks');plan=native_plan(m)
    early=pd.DataFrame(dict(date=pd.date_range('2021-01-01',periods=19373,freq='min'),instrument='a',factor=.1))
    late=pd.DataFrame(dict(date=pd.to_datetime(['2024-02-01 10:00','2025-02-03 10:00','2025-12-30 10:00']),instrument='a',factor=[.2,.3,.4]))
    frame=pd.concat([early,late],ignore_index=True)
    monkeypatch.setattr(m,'sha',lambda path: plan['scope']['late_control']['factor_sha256'] if str(path)=='late.parquet' else plan['scope']['late_control']['notebook_sha256'])
    monkeypatch.setattr(pd,'read_parquet',lambda path:late.copy())
    assert m.compare_late_control(frame,plan)['max_absolute_difference']==0
    with pytest.raises(ValueError,match='19376'):m.compare_late_control(frame.iloc[1:],plan)
    bad=frame.copy();bad.loc[len(bad)-1,'factor']+=.01
    with pytest.raises(ValueError,match='values changed'):m.compare_late_control(bad,plan)


def test_dedicated_preparer_preserves_strict_existing_native_acceptance(monkeypatch):
    m=module(monkeypatch,'prepare_early_rank_submission')
    # Execute the actual native verifier with malformed evidence; every path starts with exact M059 plan validation.
    checker=module(monkeypatch,'run_early_rank_checks');plan=native_plan(checker)
    with pytest.raises(ValueError,match='registered execution'):
        m.verify_native(dict(status='failed'),plan,ROOT/'AGENTS.md',{},'M059')
    with pytest.raises(ValueError,match='M059'):
        m.prepare('M055','missing','missing','missing')


@pytest.mark.parametrize('field,value',[('keys_equal',False),('rows',99),('max_absolute_difference',float('nan')),
    ('max_absolute_difference',.0001),('start','2022-01-02')])
def test_preparer_blocks_scored_input_mismatch(monkeypatch,field,value):
    m=module(monkeypatch,'prepare_early_rank_submission')
    spec=dict(start='2022-01-01',end='2023-12-31')
    comparison=dict(spec,keys_equal=True,rows=100,max_absolute_difference=0.)
    comparison[field]=value
    with pytest.raises(ValueError,match='registered scored input'):m.verify_comparison(comparison,spec,100,1e-7)


def test_runner_executes_candidate_once_reuses_both_caches_and_evaluates_ten_cases(monkeypatch,tmp_path):
    m=module(monkeypatch,'run_early_rank_research');monkeypatch.chdir(tmp_path)
    names=['run_early_rank_research.py','run_early_coverage_research.py','run_full135_research.py','run_platform_validation.py']
    for name in names:shutil.copyfile(ROOT/'scripts'/name,tmp_path/name)
    for identity in ['M008','M055','M059']:
        actual='M055' if identity=='M059' else identity
        shutil.copyfile(ROOT/f'notebooks/candidates/{actual}/factor.ipynb',tmp_path/(identity+'.ipynb'))
    base=pd.DataFrame(dict(date=pd.to_datetime(['2022-03-01 10:00','2022-09-01 10:00','2023-03-01 10:00','2023-09-01 10:00']),instrument='a',factor=[.1,.2,.3,.4]))
    cache=tmp_path/'.early-coverage-base-cache/7b73e3c0b933870f';cache.mkdir(parents=True)
    base.to_parquet(cache/'base.parquet',index=False)
    control_file='early-coverage-m055-20261026-dw-M055-factor.parquet';base.to_parquet(control_file,index=False)
    actual_sha=m.sha
    monkeypatch.setattr(m,'sha',lambda path:m.BASE_SHA if Path(path).name=='base.parquet' else m.CONTROL_SHA if Path(path).name==control_file else actual_sha(path))
    plan=dict(plan_id='early-rank-m059-20261026-ek',candidate='M059',sources={name:m.sha(name) for name in names},
        candidate_notebook=dict(file='M059.ipynb',sha256=m.sha('M059.ipynb')),control_notebook=dict(file='M055.ipynb',sha256=m.sha('M055.ipynb')),
        baseline_notebook=dict(file='M008.ipynb',sha256=m.sha('M008.ipynb')),datasources=dict(bar1m='authorized'),
        calculation_window=dict(start=m.START,end=m.END),windows=m.WINDOWS,control_factor=dict(file=control_file,sha256=m.CONTROL_SHA),
        control_evidence={},rank_training={},base_cache=dict(directory='.early-coverage-base-cache/7b73e3c0b933870f'))
    context=dict(notebook_sha256=plan['baseline_notebook']['sha256'],datasources=plan['datasources'],start=m.START,end=m.END)
    manifest=dict(context=context,sha256=m.BASE_SHA,rows=4,sections=4);(cache/'manifest.json').write_text(json.dumps(manifest))
    metrics=dict(ic_mean=.03,ic_ir=.6,sharpe_ratio=20.,turnover=.7,max_drawdown=.1)
    old=dict(base_cache_provenance=manifest,completed=[dict(case_id='M055-'+w['id'],metrics=metrics) for w in m.WINDOWS])
    monkeypatch.setattr(m,'verify_evidence',lambda *args:old)
    calls=[];entries={}
    for identity in ['M008','M055','M059']:
        def main(datasources,first,last,identity=identity):
            calls.append(identity)
            if identity!='M059':raise AssertionError('Cached baseline/control kernel was recomputed')
            return entries[identity]['_base_main'](datasources,first,last).assign(factor=lambda f:f.factor+1)
        entries[identity]=dict(main=main,validate_factor=lambda *args:None)
    monkeypatch.setattr(m,'load_entry',lambda path:(entries[Path(path).stem],m.sha(path)))
    monkeypatch.setitem(sys.modules,'dai',SimpleNamespace(query=lambda *args,**kwargs:SimpleNamespace(df=lambda:base[['date','instrument']].copy())))
    evaluations=[]
    def evaluate(factor_data,show):
        evaluations.append(len(factor_data));print(' '.join(k+'='+str(v) for k,v in metrics.items()))
    monkeypatch.setitem(sys.modules,'bigmodule',SimpleNamespace(M=SimpleNamespace(gifp_eval=SimpleNamespace(v1=evaluate))))
    monkeypatch.setitem(sys.modules,'resource',SimpleNamespace(RUSAGE_SELF=0,getrusage=lambda _:SimpleNamespace(ru_maxrss=1024)))
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan));m.run(path)
    state=json.loads((tmp_path/(plan['plan_id']+'.state.json')).read_text())
    assert state['status']=='complete' and calls==['M059'] and len(evaluations)==10
    assert state['factor_caches']['M055']['sha256']==m.CONTROL_SHA
    assert len(state['completed'])==10 and state['control_cache_reused'] is True
