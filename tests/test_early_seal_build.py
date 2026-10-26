"""New early parameters preserve every original M036 late numerical prediction."""

import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]


def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('early_year_notebook_test',ROOT/'scripts/build_zr_early_seals.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def environment(source,inputs):
    entry=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    names={'FEATURES','SEALS','MODEL_STARTS','COMPONENTS','BOOK_WEIGHT','LINEAR','GBDT','_tree_cache'}
    definitions=[n for n in entry.body if
        isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names
        or isinstance(n,ast.FunctionDef) and n.name in {'zscore','load_trees','predict_trees'}]
    namespace=dict(np=np,pd=pd,**inputs)
    # load_trees uses these standard-library modules from the real entrypoint.
    import base64,zlib
    namespace.update(base64=base64,zlib=zlib,json=json)
    exec(compile(ast.Module(body=definitions,type_ignores=[]),'actual-inference-helpers','exec'),namespace)
    compute=next(n for n in entry.body if isinstance(n,ast.FunctionDef) and n.name=='compute')
    begin=next(i for i,n in enumerate(compute.body) if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='row_year')
    end=next(i for i,n in enumerate(compute.body) if isinstance(n,ast.For)
        and isinstance(n.target,ast.Name) and n.target.id=='sy')
    exec(compile(ast.Module(body=compute.body[begin:end+1],type_ignores=[]),'actual-model-prediction-stage','exec'),namespace)
    return namespace


def test_actual_late_parameters_and_predictions_are_exactly_preserved(monkeypatch):
    m=builder(monkeypatch);source,_=m.notebook_code(ROOT/'notebooks/candidates/M036/factor.ipynb')
    model=json.loads((ROOT/'experiments/zr-full135-early-seals-fit-20261026-dv/parameters.json').read_text(encoding='utf-8'))
    changed=m.replace_source(source,model)
    marker='\n\n_base_main = main\n\n'
    assert changed.split(marker)[0]==source.split(marker)[0]
    days=['2024-01-31','2024-02-01','2025-02-03','2026-02-02']
    slots=pd.DatetimeIndex([pd.Timestamp(day)+pd.Timedelta(minutes=585+15*k) for day in days for k in range(16)])
    panel=SimpleNamespace(T=len(slots),N=7,slots=slots.values)
    random=np.random.default_rng(13)
    z={k:random.normal(size=(panel.T,panel.N)) for k in model['features']}
    inputs=dict(P=panel,Z=z,Z_EARLY={k:(v*1.1).astype(np.float32) for k,v in z.items()},
        present=np.ones((panel.T,panel.N),dtype=bool),slow_book=random.normal(size=(panel.T,panel.N)),
        slot_idx=np.tile(np.arange(16),len(days)))
    original=environment(source,inputs);new=environment(changed,inputs)
    for key in ['LINEAR','GBDT']:
        assert {k:v for k,v in new[key].items() if k[0]>=2024}==original[key]
    np.testing.assert_array_equal(new['F'][16:],original['F'][16:])
    assert np.isnan(original['F'][:16]).all() and np.isfinite(new['F'][:16]).all()
    perturbed=dict(inputs,Z={k:v.copy() for k,v in z.items()})
    for value in perturbed['Z'].values():value[16:]+=100
    np.testing.assert_array_equal(environment(changed,perturbed)['F'][:16],new['F'][:16])
    assert new['SEALS']==[2022,2023,2024,2025,2026]
    assert "clipped_start = max(start.normalize(), pd.Timestamp('2022-02-01'))" in changed


def test_early_seal_builder_waits_for_actual_learned_parameters(monkeypatch,tmp_path):
    m=builder(monkeypatch)
    result=m.build(tmp_path/'missing.json',tmp_path/'missing-plan.json')
    assert result['status']=='waiting'
