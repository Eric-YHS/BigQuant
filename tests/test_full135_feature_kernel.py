"""Check training-factory values against the actual embedded inference helpers."""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def test_all135_training_and_embedded_features_agree_on_independent_panels():
    import json
    nb=json.loads((ROOT/'notebooks/candidates/M036/factor.ipynb').read_text(encoding='utf-8'))
    source='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    entry=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    helpers=[n for n in entry.body if isinstance(n,ast.FunctionDef) and n.name in
        {'clean','roll','shift','tod_hist_mean','day_cummean','base_series'}]
    namespace=dict(np=np,pd=pd)
    exec(compile(ast.Module(body=helpers,type_ignores=[]),'actual-embedded-feature-kernel','exec'),namespace)
    spec=importlib.util.spec_from_file_location('actual_training_feature_kernel',ROOT/'experiments/zr_v2_v3_ens/code/feat.py')
    factory=importlib.util.module_from_spec(spec);spec.loader.exec_module(factory)
    features=ast.literal_eval(next(n.value for n in entry.body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='FEATURES'))
    fields={}
    class Panel:
        T,N=320,7
        S=pd.DataFrame(columns=sorted({n.value for n in ast.walk(ast.parse((ROOT/'experiments/zr_v2_v3_ens/code/feat.py').read_text(encoding='utf-8')))
            if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.isidentifier()}))
        def mat(self,name,dtype=np.float32):
            if name not in fields:
                seed=int.from_bytes(name.encode(),'little')%(2**32)
                values=np.random.default_rng(seed).uniform(.1,30.,size=(self.T,self.N))
                values[15,2]=np.nan;values[91,4]=0
                fields[name]=values
            return fields[name].astype(dtype)
    with np.errstate(all='ignore'):
        training=factory.base_series(Panel())
        actual=namespace['base_series'](Panel())
    for name in features:
        assert name in training and name in actual
        np.testing.assert_allclose(actual[name],training[name],rtol=0,atol=0,equal_nan=True,err_msg=name)
