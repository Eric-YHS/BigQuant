"""Standalone neural assembly preserves data boundaries and portable inference."""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gifp_factor.neural_model import predict_neural


ROOT=Path(__file__).resolve().parents[1]


def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('neural_notebook_builder_test',ROOT/'scripts/build_zr_neural.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def synthetic_model(features):
    random=np.random.default_rng(19)
    shapes=dict(w1=(151,64),b1=(64,),w2=(64,32),b2=(32,),w3=(32,1),b3=(1,))
    network=dict(architecture=dict(features=135,slots=16,hidden=[64,32],activation='tanh'),
        weights={name:random.normal(scale=.02,size=shape).tolist() for name,shape in shapes.items()})
    return dict(features=features,seals=[dict(network,seal=year) for year in [2024,2025,2026]])


def test_neural_builder_preserves_frozen_reference_and_sql(monkeypatch):
    module=builder(monkeypatch)
    source,_=module.notebook_code(ROOT/'notebooks/candidates/M036/factor.ipynb')
    model=synthetic_model(module.parent_features(source))
    changed=module.replace_neural_source(source,model)
    marker='\n\n_base_main = main\n\n'
    assert changed.split(marker)[0]==source.split(marker)[0]
    old=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    new=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name=='neural_main')
    for name in ('FEATURES','SLOT_SQL','SEALS','LOOKBACK_DAYS'):
        value=lambda entry:next(n for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name)
        assert ast.dump(value(old),include_attributes=False)==ast.dump(value(new),include_attributes=False)
    assert 'normalize_training_storage(S)' in changed
    assert 'astype(np.float32) for k in FEATURES' in changed
    assert 'GBDT' not in ast.unparse(new) and 'LINEAR' not in ast.unparse(new)
    assert '2024-02-01' in changed
    compile(changed,'standalone-neural','exec')
    helpers=[n for n in new.body if isinstance(n,ast.FunctionDef) and n.name in
        {'predict_neural','neural_inputs','validate_neural_weights'}]
    namespace={'np':np}
    exec(compile(ast.Module(body=helpers,type_ignores=[]),'embedded-forward','exec'),namespace)
    x=np.c_[np.random.default_rng(5).normal(size=(213,135)),np.arange(213)%16].astype(np.float32)
    expected=predict_neural(x,model['seals'][0],135)
    actual=namespace['predict_neural'](x,model['seals'][0],135,batch_size=17)
    np.testing.assert_allclose(expected,actual,rtol=0,atol=1e-12)


def test_neural_builder_waits_for_actual_parameters(tmp_path,monkeypatch):
    module=builder(monkeypatch)
    assert module.build(tmp_path/'missing.json',tmp_path/'missing-plan.json')['status']=='waiting'


def test_neural_builder_rejects_input_order_changes(monkeypatch):
    module=builder(monkeypatch)
    source,_=module.notebook_code(ROOT/'notebooks/candidates/M036/factor.ipynb')
    model=synthetic_model(module.parent_features(source)[::-1])
    with pytest.raises(ValueError,match='feature order'):
        module.replace_neural_source(source,model)
