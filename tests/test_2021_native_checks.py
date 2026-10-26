from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_2021_prefix_checks as checks


def plan():
    value=json.loads((ROOT/'configs/full135_native_m055_dx_plan.json').read_bytes())
    value.update(experiment='M056',prefix_dependency_sha256=checks.PREFIX_DEPENDENCY_SHA256,requests=checks.REQUESTS)
    value['scope']['comparison_components'].update(start=checks.REFERENCE[0],end=checks.REFERENCE[1])
    value['scope']['evaluations'][0].update(case_id='M056-PRIMARY21',start=checks.REFERENCE[0],end=checks.REFERENCE[1])
    value['scope']['late_controls']=[dict(c,notebook='control.ipynb',factor='control.parquet') for c in checks.CONTROLS]
    return value


def test_prefix_native_checker_keeps_the_complete_five_year_scope():
    value=plan();checks.validate_plan(value)
    value['scope']['start']='2022-01-01 00:00:00'
    with pytest.raises(ValueError,match='five-year'):checks.validate_plan(value)


@pytest.mark.parametrize('mutation',['control_hash','missing_boundary','wrong_candidate'])
def test_prefix_native_checker_rejects_incomplete_or_changed_lineage(mutation):
    value=plan()
    if mutation=='control_hash':value['scope']['late_controls'][0]['factor_sha256']='0'*64
    elif mutation=='missing_boundary':value['requests']=value['requests'][:2]
    else:value['experiment']='M055'
    with pytest.raises(ValueError):checks.validate_plan(value)
