from copy import deepcopy

import numpy as np
import pytest

from gifp_factor.balanced_parameters import mix_prefix_snapshots


def snapshots():
    base=dict(cutoff='2024-01-01',latest_origin='2023-12-28 15:00',latest_endpoint='2023-12-29 15:00',
              training_rows=60000,slot_training_sections=[20]*16,training_days=20,weights=np.ones((16,48)).tolist())
    risk=dict(base,training_rows=59000,latest_risk_source='2023-12-26',weights=np.full((16,48),3.).tolist())
    return [base],[risk]


@pytest.mark.parametrize('weight',[.25,.5])
def test_combination_has_exact_coefficients_and_both_sample_audits(weight):
    raw,risk=snapshots()
    result=mix_prefix_snapshots(raw,risk,weight)[0]
    np.testing.assert_array_equal(result['weights'],np.full((16,48),1+2*weight))
    assert result['training_rows']==60000
    assert result['component_training']['residual']['training_rows']==59000
    assert raw[0]['weights'][0][0]==1.


def test_combination_rejects_mismatched_cutoffs_and_future_risk():
    raw,risk=snapshots()
    risk[0]['cutoff']='2025-01-01'
    with pytest.raises(ValueError,match='dates'):
        mix_prefix_snapshots(raw,risk)
    raw,risk=snapshots()
    risk[0]['latest_risk_source']='2023-12-28'
    with pytest.raises(ValueError,match='future risk'):
        mix_prefix_snapshots(raw,risk)


def test_future_snapshot_values_cannot_change_the_previous_derived_snapshot():
    raw,risk=snapshots()
    expected=mix_prefix_snapshots(raw,risk)[0]
    next_raw=deepcopy(raw[0])
    next_risk=deepcopy(risk[0])
    for item in (next_raw,next_risk):
        item['cutoff']='2025-01-01'
        item['weights']=np.full((16,48),1e10).tolist()
    actual=mix_prefix_snapshots(raw+[next_raw],risk+[next_risk])[0]
    assert actual==expected


def test_registered_derived_parameters_match_their_recorded_weight():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    raw=json.loads((root/'parameters/slot_year/parameters.json').read_text(encoding='utf-8'))
    risk=json.loads((root/'parameters/slot_residual/parameters.json').read_text(encoding='utf-8'))
    for name in ('slot_residual_balanced','slot_residual_quarter'):
        model=json.loads((root/f'parameters/{name}/parameters.json').read_text(encoding='utf-8'))
        weight=model['residual_coefficient_weight']
        expected=mix_prefix_snapshots(raw['snapshots'],risk['snapshots'],weight)
        assert model['snapshots']==expected
