"""The 138-feature Notebook embeds all causal helpers and preserves controls."""

import ast
import datetime as dt
import importlib.util
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from gifp_factor.queue_replenishment import compute_reference,KEYS,FEATURES

ROOT=Path(__file__).resolve().parents[1]


def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('queue138_builder_test',ROOT/'scripts/build_zr_queue138.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def test_embedded_helpers_run_on_quotes_and_empty_authorized_history(monkeypatch):
    m=builder(monkeypatch);namespace=dict(np=np,pd=pd,re=re,dt=dt)
    exec(m.queue_helpers(),namespace)
    raw=pd.DataFrame(dict(date=pd.date_range('2024-01-02 09:31',periods=30,freq='min'),
        instrument_id=3,bid_price1=10.,ask_price1=10.01,bid_volume1=np.tile([100.,20.,80.],10),ask_volume1=120.))
    class Response:
        def __init__(self,frame):self.frame=frame
        def df(self):return self.frame
    observed=[]
    def query(sql,**kwargs):observed.append((sql,kwargs));return Response(raw)
    result=namespace['queue_fetch_features']({'bar1m':'authorized_quotes'},'2024-01-02','2024-01-02',query=query)
    pd.testing.assert_frame_equal(result,compute_reference(raw,'2024-01-02','2024-01-02')[KEYS+FEATURES])
    assert 'authorized_quotes' in observed[0][0] and observed[0][1]['compression'] is True
    empty=namespace['queue_fetch_features']({'bar1m':'authorized_quotes'},'2024-01-02','2024-01-02',query=lambda *a,**k:Response(raw.iloc[:0]))
    assert empty.empty and list(empty)==KEYS+FEATURES
    assert str(empty.date.dtype)=='datetime64[ns]' and empty.instrument_id.dtype==np.dtype('int64')


def test_queue_feature_model_preserves_reference_sql_and_fixed_assembler(monkeypatch):
    m=builder(monkeypatch);source,_=m.original.notebook_code(ROOT/'notebooks/candidates/M036/factor.ipynb')
    features=m.original.parent_features(source)+m.EXTRA
    tree=dict(feat=[138],thr=[7.5],left=[-1],right=[-2],leaf=[-.25,.75])
    model=dict(features=features,seals=[dict(seal=year,linear={k:[.01]*16 for k in features},
        trees={head:[tree]*120 for head in ['gb','clf5','clf12','clf25']}) for year in [2024,2025,2026]])
    changed=m.replace_source(source,model)
    marker='\n\n_base_main = main\n\n'
    assert changed.split(marker)[0]==source.split(marker)[0]
    old=ast.parse(source);new=ast.parse(changed)
    select=lambda module:next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    before,after=select(old),select(new)
    for name in ['SLOT_SQL','LOOKBACK_DAYS','SEALS','COMPONENTS','BOOK_WEIGHT']:
        value=lambda entry:next(n for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name)
        assert ast.dump(value(before),include_attributes=False)==ast.dump(value(after),include_attributes=False)
    functions=lambda module:{n.name:ast.dump(n,include_attributes=False) for n in module.body if isinstance(n,ast.FunctionDef) and n.name!='tree_components_main'}
    assert functions(old)==functions(new)
    assignment=next(n for n in after.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='FEATURES')
    assert ast.literal_eval(assignment.value)==features
    assert 'for k in FEATURES[:135]' in changed and 'queue_standardize_inputs(queue_raw)' in changed
    compile(changed,'queue138-standalone-test','exec')
