import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import prepare_full135_submission as module


def test_running_native_execution_cannot_prepare_a_submission():
    path=ROOT/'configs/full135_native_m055_dx_plan.json'
    plan=json.loads(path.read_bytes())
    with pytest.raises(ValueError,match='complete registered execution'):
        module.verify_native(dict(status='running'),plan,path,{},'M055')


@pytest.mark.parametrize('field,value', [('keys_equal',False),('rows',99),('max_absolute_difference',float('nan')),('max_absolute_difference',.0001),('start','2022-01-02')])
def test_score_input_mismatch_blocks_submission(field,value):
    spec=dict(start='2022-01-01',end='2023-12-31')
    comparison=dict(spec,keys_equal=True,rows=100,max_absolute_difference=0.)
    comparison[field]=value
    with pytest.raises(ValueError,match='registered scored input'):
        module.verify_comparison(comparison,spec,100,1e-7)
