"""Mature ranking groups, actual LambdaRank export and exact M055 preservation."""

import ast
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


ROOT=Path(__file__).resolve().parents[1]


def module(monkeypatch,name):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def test_future_labels_are_excluded_before_grouping_and_rowkeys_are_stable(monkeypatch):
    m=module(monkeypatch,'train_zr_early_rank')
    full=module(monkeypatch,'train_zr_full135')
    origins=np.repeat(np.array(['2021-12-28T10:00','2021-12-30T10:00','2021-12-31T10:00'],dtype='datetime64[ns]'),60)
    ends=origins+np.timedelta64(1,'D');ends[-60:]=np.datetime64('2022-01-04T10:00')
    risk=origins.astype('datetime64[D]')-np.timedelta64(2,'D')
    ids=np.tile(np.arange(60),3);y=np.tile(np.arange(60,dtype=float),3)
    mask,_,_=full.mature_window(origins,ends,risk,2022,'all_history')
    indices,labels,groups,audit=m.grouped_relevance(origins,ids,y,mask)
    assert indices.tolist()==list(range(120)) and groups.tolist()==[60,60]
    assert audit['top_relevance_counts']==[24]*5
    shuffled=np.random.default_rng(7).permutation(180)
    actual=m.grouped_relevance(origins[shuffled],ids[shuffled],y[shuffled],mask[shuffled])
    np.testing.assert_array_equal(labels,actual[1]);assert audit==actual[3]
    y[-60:]=np.nan
    assert m.grouped_relevance(origins,ids,y,mask)[3]==audit
    bad_ids=ids.copy();bad_ids[1]=0
    with pytest.raises(ValueError,match='Duplicate'):
        m.grouped_relevance(origins,bad_ids,y,mask)


def test_actual_lightgbm_group_fit_and_combined_export(monkeypatch):
    pytest.importorskip('lightgbm')
    m=module(monkeypatch,'train_zr_early_rank');causal=module(monkeypatch,'train_zr_v2_sealed_v2')
    random=np.random.default_rng(7);x=random.normal(size=(1800,6)).astype(np.float32)
    origins=np.repeat(np.arange(30).astype('datetime64[D]'),60);ids=np.tile(np.arange(60),30)
    y=x[:,0]+.5*x[:,1]*x[:,2]
    indices,labels,groups,audit=m.grouped_relevance(origins,ids,y,np.ones(len(y),dtype=bool))
    trees,errors,counts=m.fit_pair(x,indices,labels,groups,causal,
        params=dict(m.PARAMS,num_threads=1,min_data_in_leaf=15),rounds=120)
    assert counts==dict(top=120,reverse=120) and len(trees)==240
    assert max(errors.values())<1e-8 and np.std(causal.predict_trees(x[:60],trees))>.1
    assert audit['group_count']==30


def fake_model(m):
    from import_zr_full135 import feature_names
    baseline=json.loads((ROOT/'experiments/zr-full135-early-seals-fit-20261026-dv/parameters.json').read_text())
    seals=[]
    for parent in baseline['seals']:
        record={k:parent[k] for k in ['seal','cutoff','available_from','window_start','earliest_origin','latest_origin','latest_endpoint','latest_risk_source']}
        rows=parent['training_rows'];groups=int(np.ceil(rows/300));counts=[rows//5]*5;counts[-1]+=rows-sum(counts)
        record.update(trees=[dict(feat=[],thr=[],left=[],right=[],leaf=[.1]),dict(feat=[],thr=[],left=[],right=[],leaf=[-.2])],
            head_tree_counts=dict(top=1,reverse=1),tree_export_max_absolute_difference=dict(top=0.,reverse=0.,combined=0.),
            ranking_audit=dict(mature_rows=rows,training_rows=rows,group_count=groups,min_group_size=rows//groups,
                max_group_size=300,dropped_rows=0,dropped_groups=0,tied_groups=0,top_relevance_counts=counts,
                reverse_relevance_counts=counts[::-1],selected_row_key_sha256='a'*64,group_sizes_sha256='b'*64,top_labels_sha256='c'*64))
        seals.append(record)
    model=dict(plan_id='test',status='complete',features=feature_names(ROOT/'notebooks/candidates/M055/factor.ipynb'),
        params=m.PARAMS,design=m.DESIGN,provenance={},seals=seals)
    return model,baseline


def test_importer_rejects_future_labels_bad_groups_and_export(monkeypatch):
    m=module(monkeypatch,'import_zr_early_rank');model,baseline=fake_model(m)
    assert len(m.validate_model(model,model['features'],baseline))==2
    for key,value,match in [('latest_endpoint','2022-01-01','boundary'),
                           ('head_tree_counts',dict(top=121,reverse=1),'counts'),
                           ('tree_export_max_absolute_difference',dict(top=0.,reverse=0.,combined=1e-7),'exports')]:
        bad=copy.deepcopy(model);bad['seals'][0][key]=value
        with pytest.raises(ValueError,match=match):m.validate_model(bad,model['features'],baseline)
    bad=copy.deepcopy(model);bad['seals'][0]['ranking_audit']['mature_rows']+=1
    with pytest.raises(ValueError,match='dimensions'):m.validate_model(bad,model['features'],baseline)


def test_builder_changes_only_two_early_gb_payloads_and_supports_variable_trees(monkeypatch):
    importer=module(monkeypatch,'import_zr_early_rank');model,_=fake_model(importer)
    builder=module(monkeypatch,'build_zr_early_rank')
    source,_=builder.notebook_code(ROOT/'notebooks/candidates/M055/factor.ipynb')
    changed=builder.replace_source(source,model)
    def assignment(text,name):
        entry=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
        return next(n for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name)
    before=ast.literal_eval(assignment(source,'GBDT').value);after=ast.literal_eval(assignment(changed,'GBDT').value)
    assert {k for k in before if before[k]!=after[k]}=={(2022,'gb'),(2023,'gb')}
    assert ast.dump(assignment(source,'LINEAR'))==ast.dump(assignment(changed,'LINEAR'))
    original_tree=ast.parse(source);changed_tree=ast.parse(changed)
    for parsed in [original_tree,changed_tree]:
        entry=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
        node=next(n for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='GBDT')
        node.value=ast.Constant(value='payload')
    assert ast.dump(original_tree)==ast.dump(changed_tree)
    import base64,zlib
    arrays=json.loads(zlib.decompress(base64.b64decode(after[(2022,'gb')])).decode())
    assert len(arrays)==2
    assert builder.build(ROOT/'.local/missing-early-rank-parameters.json',ROOT/'.local/missing-plan.json')['status']=='waiting'
