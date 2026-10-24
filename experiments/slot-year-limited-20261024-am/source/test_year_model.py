from copy import deepcopy

import numpy as np
import pytest

from gifp_factor import year_model


def parameters():
    return {'snapshots':[dict(cutoff=f'{year}-01-01 00:00:00',
        latest_origin=f'{year-1}-12-28 15:00:00',latest_endpoint=f'{year-1}-12-29 15:00:00',
        training_rows=1000000,training_days=240,slot_training_sections=[240]*16,
        weights=np.full((16,48),year).tolist()) for year in (2023,2024,2025)]}


def test_prefix_selection_uses_latest_fully_matured_year():
    model=parameters()
    assert year_model.choose_year_snapshot('2022-12-31',model) is None
    assert year_model.choose_year_snapshot('2024-01-01',model)['cutoff']=='2024-01-01 00:00:00'
    assert year_model.choose_year_snapshot('2024-12-31 15:00',model)['cutoff']=='2024-01-01 00:00:00'


def test_changing_future_weights_does_not_change_earlier_selection():
    model=parameters()
    expected=deepcopy(year_model.choose_year_snapshot('2024-06-01',model))
    model['snapshots'][-1]['weights']=np.full((16,48),1e100).tolist()
    assert year_model.choose_year_snapshot('2024-06-01',model)==expected


def test_selected_parameters_reject_future_training_endpoint():
    model=parameters()
    model['snapshots'][1]['latest_endpoint']='2024-01-01 00:00:00'
    with pytest.raises(ValueError):
        year_model.choose_year_snapshot('2024-06-01',model)


def test_frozen_prefix_prediction_does_not_require_runtime_training_rows(monkeypatch):
    monkeypatch.setattr(year_model,'YEAR_PARAMETERS',parameters())
    weights,audit=year_model.fit_slot_weights(None,None,None,'2024-08-01')
    np.testing.assert_array_equal(weights,np.full((16,48),2024.))
    assert audit['history_kind']=='year_prefix'
    assert audit['snapshot_cutoff']=='2024-01-01 00:00:00'
    assert audit['training_days']==240


def test_embedded_year_candidates_select_past_parameters_after_future_mutation():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    for identity in ('M007','M008'):
        notebook=json.loads((root/f'notebooks/candidates/{identity}/factor.ipynb').read_text(encoding='utf-8'))
        namespace={'__name__':'factor_loader'}
        exec(compile(''.join(notebook['cells'][1]['source']),identity,'exec'),namespace)
        expected,audit=namespace['fit_slot_weights'](None,None,None,'2024-06-01')
        for snapshot in namespace['YEAR_PARAMETERS']['snapshots']:
            if snapshot['cutoff']>'2024-06-01':
                snapshot['weights']=np.full((16,48),1e10).tolist()
        actual,repeated=namespace['fit_slot_weights'](None,None,None,'2024-06-01')
        np.testing.assert_array_equal(actual,expected)
        assert audit==repeated
        assert audit['snapshot_cutoff']=='2024-01-01 00:00:00'
