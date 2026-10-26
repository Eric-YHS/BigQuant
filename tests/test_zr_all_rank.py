"""Five mature prefixes and GB-only annual ranking precision preservation."""

import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT=Path(__file__).resolve().parents[1]


def module(monkeypatch,name):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def test_all_five_independent_prefix_catalogues_and_maturity(monkeypatch):
    m=module(monkeypatch,'train_zr_all_rank')
    plan=json.loads((ROOT/'configs/zr_all_rank_training_plan.json').read_text(encoding='utf-8'))
    plan['feature_eligibility_audit']['path']=str(ROOT/'configs/all_rank_feature_audit.json')
    features=json.loads((ROOT/'experiments/zr-full135-cache-20261026-cv/manifest.json').read_text(encoding='utf-8'))['context']['features']
    m.verify_eligibility(plan,features)
    tree=ast.parse((ROOT/'scripts/train_zr_all_rank.py').read_text(encoding='utf-8'))
    run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    loop=next(n for n in ast.walk(run) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='year')
    assert ast.literal_eval(loop.iter)==[2022,2023,2024,2025,2026]
    full=module(monkeypatch,'train_zr_full135')
    for year in range(2022,2027):
        origins=np.array([f'{year-1}-12-28T10:00',f'{year-1}-12-31T10:00'],dtype='datetime64[ns]')
        ends=np.array([f'{year-1}-12-29T10:00',f'{year}-01-02T10:00'],dtype='datetime64[ns]')
        risk=origins.astype('datetime64[D]')-np.timedelta64(2,'D')
        mask,_,_=full.mature_window(origins,ends,risk,year,'all_history')
        np.testing.assert_array_equal(mask,[True,False])


def test_actual_all_rank_pair_export(monkeypatch):
    pytest.importorskip('lightgbm')
    m=module(monkeypatch,'train_zr_all_rank');causal=module(monkeypatch,'train_zr_v2_sealed_v2')
    random=np.random.default_rng(7);x=random.normal(size=(1800,136)).astype(np.float32)
    origins=np.repeat(np.arange(30).astype('datetime64[D]'),60);ids=np.tile(np.arange(60),30)
    indices,labels,groups,_=m.grouped_relevance(origins,ids,x[:,0]+x[:,1]*x[:,2],np.ones(len(x),bool))
    trees,errors,counts=m.fit_pair(x,indices,labels,groups,causal,dict(m.PARAMS,min_data_in_leaf=15,num_threads=1))
    assert counts==dict(top=120,reverse=120) and len(trees)==240 and max(errors.values())<1e-8


def test_builder_preserves_all_other_components_and_uses_only_training_float32_for_gb(monkeypatch):
    m=module(monkeypatch,'build_zr_all_rank')
    helper_spec=importlib.util.spec_from_file_location('early_preservation_helper',ROOT/'tests/test_early_seal_build.py')
    helper=importlib.util.module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
    source,_=m.notebook_code(ROOT/'notebooks/candidates/M055/factor.ipynb');features=m.parent_features(source)
    rank_tree=dict(feat=[0],thr=[0.],left=[-1],right=[-2],leaf=[-.1,.2])
    model=dict(features=features,seals=[dict(seal=year,trees=[rank_tree]) for year in range(2022,2027)])
    changed=m.replace_source(source,model)
    days=['2022-03-01','2023-03-01','2024-03-01','2025-03-03','2026-03-02']
    slots=pd.DatetimeIndex([pd.Timestamp(day)+pd.Timedelta(minutes=585+15*k) for day in days for k in range(16)])
    panel=SimpleNamespace(T=len(slots),N=17,slots=slots.values)
    random=np.random.default_rng(13);z={k:random.normal(size=(panel.T,panel.N)) for k in features}
    early={k:(v+random.normal(size=v.shape)).astype(np.float32) for k,v in z.items()}
    inputs=dict(P=panel,Z=z,Z_EARLY=early,present=np.ones((panel.T,panel.N),bool),
        slow_book=random.normal(size=(panel.T,panel.N)),slot_idx=np.tile(np.arange(16),len(days)))
    original=helper.environment(source,inputs);new=helper.environment(changed,inputs)
    for name in ['lin','clf5','clf12','clf25','book']:np.testing.assert_array_equal(new['CZ'][name],original['CZ'][name])
    assert new['LINEAR']==original['LINEAR']
    assert {k for k in original['GBDT'] if original['GBDT'][k]!=new['GBDT'][k]}=={(year,'gb') for year in range(2022,2027)}
    perturbed=dict(inputs,Z={k:-v for k,v in z.items()})
    np.testing.assert_array_equal(helper.environment(changed,perturbed)['CZ']['gb'],new['CZ']['gb'])
    changed_precision=dict(inputs,Z_EARLY={k:-v for k,v in early.items()})
    different=helper.environment(changed,changed_precision)
    assert np.max(np.abs(different['CZ']['gb']-new['CZ']['gb']))>.1
    for name in ['lin','clf5','clf12','clf25','book']:np.testing.assert_array_equal(different['CZ'][name][32:],new['CZ'][name][32:])
    assert "rank_X = np.empty((len(rr), len(FEATURES) + 1), dtype=np.float32)" in changed


def test_importer_requires_all_five_complete_causal_seals(monkeypatch):
    m=module(monkeypatch,'import_zr_all_rank')
    features=m.feature_names(ROOT/'notebooks/candidates/M055/factor.ipynb')
    base=json.loads((ROOT/'experiments/zr-full135-early-seals-fit-20261026-dv/parameters.json').read_text(encoding='utf-8'))
    base['seals']+=json.loads((ROOT/'experiments/zr-full135-all-fit-20261026-df/parameters.json').read_text(encoding='utf-8'))['seals']
    records=[]
    for p in base['seals']:
        rows=p['training_rows'];groups=int(np.ceil(rows/300));counts=[rows//5]*5;counts[-1]+=rows-sum(counts)
        r={k:p[k] for k in ['seal','cutoff','available_from','window_start','earliest_origin','latest_origin','latest_endpoint','latest_risk_source']}
        r.update(trees=[dict(feat=[],thr=[],left=[],right=[],leaf=[.1])]*2,head_tree_counts=dict(top=1,reverse=1),
            tree_export_max_absolute_difference=dict(top=0.,reverse=0.,combined=0.),ranking_audit=dict(mature_rows=rows,training_rows=rows,
                group_count=groups,min_group_size=rows//groups,max_group_size=300,dropped_rows=0,dropped_groups=0,tied_groups=0,
                top_relevance_counts=counts,reverse_relevance_counts=counts[::-1],selected_row_key_sha256='a'*64,group_sizes_sha256='b'*64,top_labels_sha256='c'*64))
        records.append(r)
    model=dict(plan_id='test',status='complete',features=features,params=m.PARAMS,design=m.DESIGN,provenance={},seals=records)
    assert len(m.validate_model(model,features,base))==5
    bad=deepcopy(model);bad['seals']=bad['seals'][:2]
    with pytest.raises(ValueError,match='five annual'):m.validate_model(bad,features,base)
    bad=deepcopy(model);bad['seals'][3]['latest_endpoint']='2025-01-02'
    with pytest.raises(ValueError,match='boundary'):m.validate_model(bad,features,base)
