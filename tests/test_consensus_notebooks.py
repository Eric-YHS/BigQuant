import ast
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from gifp_factor.baseline import _bounds
from gifp_factor.consensus_blend import consensus_blend
from test_consensus_blend import inputs

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import build_consensus_candidates as builder


@pytest.mark.parametrize('identity',['M057','M058'])
def test_packaged_model_kernels_and_intraday_entry_match_registered_screen(identity):
    parent,_=builder.notebook_code(ROOT/'notebooks/candidates/M055/factor.ipynb')
    source,_=builder.notebook_code(ROOT/f'notebooks/candidates/{identity}/factor.ipynb')
    assert source==builder.candidate_source(parent,builder.SPECS[identity])
    original=next(n for n in ast.parse(parent).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    current=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    assert ast.dump(original,include_attributes=False)==ast.dump(current,include_attributes=False)
    base,components=inputs();calls=[]
    def reference(mapping,start,end):
        calls.append((start,end));return base.loc[base.date.between(start,end)].copy()
    def model(mapping,start,end):return components.loc[components.date.between(start,end)].copy()
    selected=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='consensus_blend'
        or isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='CONSENSUS_SPEC']
    main=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main'][-1]
    ns=dict(np=np,pd=pd,_bounds=_bounds,_base_main=reference,tree_components_main=model)
    exec(compile(ast.Module(body=selected+[main],type_ignores=[]),'actual-packaged-consensus-entry','exec'),ns)
    actual=ns['main']({'bar1m':'authorized'},'2024-02-01 10:00','2024-02-01')
    expected=consensus_blend(base,components,builder.SPECS[identity]);expected=expected.loc[expected.date.ge('2024-02-01 10:00')].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected)
    assert calls[0][0]==pd.Timestamp('2024-02-01') and calls[0][1]==pd.Timestamp('2024-02-02')-pd.Timedelta(microseconds=1)
