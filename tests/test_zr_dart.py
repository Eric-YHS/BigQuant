"""Verify the fixed randomized-threshold branch retains causal baseline evidence."""

import ast
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


ROOT=Path(__file__).resolve().parents[1]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    return tuple(load(name,ROOT/'scripts'/(name+'.py')) for name in
        ['train_zr_dart','import_zr_dart','build_zr_dart'])


@pytest.fixture
def exported(tmp_path,monkeypatch,modules):
    _,imp,_=modules
    fixtures=load('dart_synthetic_import_fixture',ROOT/'tests/test_zr_refit_import.py')
    monkeypatch.setattr(imp,'ROOT',tmp_path)
    monkeypatch.setattr(fixtures.imp,'ROOT',tmp_path)
    (tmp_path/'scripts').mkdir()
    fixtures.write_json(tmp_path/'team_factors/zr_v2_linear_gbdt/factor.ipynb',dict(cells=[dict(
        cell_type='code',source='def main():\n    FEATURES = '+repr(fixtures.FEATURES)+'\n')]))
    model,plan,trainer,baseline=fixtures.huber_fixture(tmp_path)
    model['params'].pop('alpha')
    model['params'].update(objective='regression',boosting_type='dart',drop_seed=7,drop_rate=.1,skip_drop=.5,max_drop=50,uniform_drop=False)
    model['provenance'].update(algorithm_change={'boosting_type':'dart','drop_seed':7,'drop_rate':.1,'skip_drop':.5,'max_drop':50,'uniform_drop':False},
        parameter_reference='https://lightgbm.readthedocs.io/en/stable/Parameters.html#boosting')
    def write():
        return fixtures.write_json(tmp_path/'incoming-extra.json',model)
    return imp,model,plan,trainer,baseline,write


def test_dart_import_accepts_complete_fixed_parameters_and_preserved_linear(exported):
    imp,model,plan,trainer,baseline,write=exported
    path=write()
    result=imp.import_parameters(path,plan,baseline,trainer_name=trainer)
    assert result['params']['boosting_type']=='dart' and result['params']['drop_seed']==7
    target=imp.ROOT/'experiments'/model['plan_id']/'parameters.json'
    assert target.read_bytes()==path.read_bytes()
    assert [s['tree_count'] for s in result['seals']]==[120]*3


def test_registered_two_thread_budget_preserves_all_other_model_parameters(exported):
    imp,model,plan_path,trainer,baseline,write=exported
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    plan['num_threads']=2
    text=json.dumps(plan,ensure_ascii=False,indent=2)+'\n'
    plan_path.write_text(text,encoding='utf-8')
    (imp.ROOT/'experiments'/plan['plan_id']/'source'/plan_path.name).write_text(text,encoding='utf-8')
    model['params']['num_threads']=2
    model['provenance']['plan_sha256']=imp.sha256(plan_path)
    result=imp.import_parameters(write(),plan_path,baseline,trainer_name=trainer)
    assert result['params']['num_threads']==2


@pytest.mark.parametrize('change',[
    lambda m:m.update(status='training'),
    lambda m:m['params'].update(boosting_type='gbdt'),
    lambda m:m['params'].update(uniform_drop=0),
    lambda m:m['params'].update(drop_seed=8),
    lambda m:m['params'].update(alpha=.9),
    lambda m:m['seals'][0]['linear']['feature_0'].__setitem__(0,.2),
    lambda m:m['provenance']['cache_sha256'].update(x='0'*64),
    lambda m:m['seals'][0].update(available_from='2024-01-01'),
    lambda m:m['seals'][0].update(latest_endpoint='2024-01-01'),
    lambda m:m['seals'][0]['trees'].pop(),
])
def test_dart_rejects_partial_or_changed_model_lineage(exported,change):
    imp,model,plan,trainer,baseline,write=exported
    change(model)
    with pytest.raises(ValueError):
        imp.import_parameters(write(),plan,baseline,trainer_name=trainer)


def test_trainer_source_diff_preserves_training_loop_and_fixed_array_lineage(modules):
    trainer,*_=modules
    original=(ROOT/'scripts/train_zr_model_variants.py').read_text(encoding='utf-8')
    expected=original.replace("ALGORITHM = dict(objective='huber', alpha=.9)",
        "ALGORITHM = dict(boosting_type='dart', drop_seed=7, drop_rate=.1, skip_drop=.5, max_drop=50, uniform_drop=False)").replace('Parameters.html#alpha','Parameters.html#boosting')
    expected=expected.replace('Huber','DART').replace('huber_seal_complete','dart_seal_complete')
    expected=expected.replace('if not np.isfinite(error) or error > 1e-8:',
        'if not np.isfinite(error) or error >= 1e-8 or len(trees) != 120:')
    actual=Path(trainer.__file__).read_text(encoding='utf-8')
    assert ast.dump(ast.parse(actual))==ast.dump(ast.parse(expected))
    assert trainer.ALGORITHM=={'boosting_type':'dart','drop_seed':7,'drop_rate':.1,'skip_drop':.5,'max_drop':50,'uniform_drop':False}


def test_real_lightgbm_dart_exports_exact_predictions(modules):
    lgb=pytest.importorskip('lightgbm')
    baseline=load('extra_tree_export_helper',ROOT/'scripts/train_zr_v2_sealed_v2.py')
    trainer,*_=modules
    rng=np.random.default_rng(7)
    x=rng.normal(size=(600,4)).astype(np.float32)
    y=x[:,0]**2-x[:,1]+rng.normal(scale=.1,size=600)
    params=dict(objective='regression',min_data_in_leaf=10,num_leaves=7,verbose=-1,
        num_threads=1,seed=7,deterministic=True,force_row_wise=True,**trainer.ALGORITHM)
    fitted=lgb.train(params,lgb.Dataset(x,label=y),num_boost_round=120)
    trees=[baseline.flatten(t['tree_structure']) for t in fitted.dump_model()['tree_info']]
    assert len(trees)==120
    np.testing.assert_allclose(fitted.predict(x,raw_score=True),baseline.predict_trees(x,trees),rtol=0,atol=1e-8)


def test_builder_calls_strict_import_and_keeps_native_code_equal_except_payload(modules,tmp_path,monkeypatch):
    _,_,builder=modules
    baseline=json.loads((ROOT/'experiments/zr-v2-clipped-fit-20261025-cd/parameters.json').read_text(encoding='utf-8'))
    model=copy.deepcopy(baseline)
    model['params'].update(boosting_type='dart',drop_seed=7,drop_rate=.1,skip_drop=.5,max_drop=50,uniform_drop=False)
    model['provenance']=dict(causal_training=baseline['provenance'],algorithm_change={'boosting_type':'dart','drop_seed':7,'drop_rate':.1,'skip_drop':.5,'max_drop':50,'uniform_drop':False})
    path=tmp_path/'synthetic-model.json';path.write_text(json.dumps(model),encoding='utf-8')
    imported=[];captured=[]
    monkeypatch.setattr(builder,'import_parameters',lambda *a,**kw:imported.append((a,kw)))
    monkeypatch.setattr(builder,'write_notebook',lambda *a:captured.append(a))
    builder.build(path,builder.sha(path),'dart')
    assert len(imported)==1
    identity,_,source,metadata=captured[0]
    assert identity=='M047' and metadata['algorithm']=='dart'
    assert metadata['child_weights']=={'full_v3':1.,'M008':1.,'refit_v2':1.5}
    scope={'__name__':'synthetic_M047'};exec(compile(source,'<M047>','exec'),scope)
    assert callable(scope['main'])
    old=builder.code(ROOT/'notebooks/candidates/M041/factor.ipynb')
    def without_payload(text):
        tree=ast.parse(text)
        for n in tree.body:
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REFIT_PAYLOAD' for t in n.targets):
                n.value=ast.Constant('payload')
        return ast.dump(tree)
    assert without_payload(source)==without_payload(old)
