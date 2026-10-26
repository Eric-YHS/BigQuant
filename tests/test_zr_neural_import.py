"""Actual trained neural artifact acceptance and maturity tamper rejection."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]


def inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('neural_import_acceptance_test',ROOT/'scripts/import_zr_neural.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    path=ROOT/'configs/zr_neural_training_v2_plan.json'
    plan=json.loads(path.read_text(encoding='utf-8'))
    model=json.loads((ROOT/'experiments'/plan['plan_id']/'parameters.json').read_text(encoding='utf-8'))
    return module,model,plan,path


def test_actual_trained_neural_artifact_has_three_accepted_mature_seals(monkeypatch):
    module,model,plan,path=inputs(monkeypatch)
    audits=module.validate_model(model,plan,path)
    assert [a['seal'] for a in audits]==[2024,2025,2026]
    assert all(a['export_max_absolute_difference']<2e-7 for a in audits)


@pytest.mark.parametrize('kind',['future_endpoint','early_activation','missing_epoch','bad_shape','changed_seed'])
def test_changed_training_or_inference_contract_is_rejected(monkeypatch,kind):
    module,model,plan,path=inputs(monkeypatch)
    model=deepcopy(model)
    if kind=='future_endpoint':model['seals'][0]['latest_endpoint']='2024-01-02 15:00:00'
    elif kind=='early_activation':model['seals'][0]['available_from']='2024-01-01 00:00:00'
    elif kind=='missing_epoch':model['seals'][0]['epochs'].pop()
    elif kind=='bad_shape':model['seals'][0]['weights']['w1'].pop()
    elif kind=='changed_seed':model['params']['seed']=8
    with pytest.raises(ValueError):module.validate_model(model,plan,path)
