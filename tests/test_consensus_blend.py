import numpy as np
import pandas as pd
import pytest

from gifp_factor.consensus_blend import consensus_blend
from gifp_factor.zr_successor import blend_components


def inputs():
    rng = np.random.default_rng(44)
    dates = pd.to_datetime(['2024-02-01 09:45', '2024-02-01 10:00', '2024-02-01 10:15', '2024-02-01 13:15'])
    base = pd.DataFrame([(d, str(i), rng.normal()) for d in dates for i in range(25)], columns=['date','instrument','factor'])
    components = base[['date','instrument']].copy()
    for name in ['lin','gb','clf5','clf12','clf25','book']:
        components['c_'+name] = rng.normal(size=len(base))
    return base, components


def test_linear_control_reproduces_original_ensemble_exactly():
    base, components = inputs()
    spec = dict(component_weights=dict(lin=.5,gb=1.,clf5=1.,clf12=1.,clf25=1.,book=.5),base_weight=1.,tree_weight=1.)
    pd.testing.assert_frame_equal(consensus_blend(base,components,dict(mode='linear')), blend_components(base,components,spec))


@pytest.mark.parametrize('spec', [dict(mode='consensus',strength=.5),dict(mode='bounded_heads',scale=1.5),dict(mode='linear',memory=.3)])
def test_future_opinions_cannot_change_earlier_predictions(spec):
    base, components = inputs()
    first = consensus_blend(base,components,spec)
    changed = components.copy()
    changed.loc[changed.date.gt('2024-02-01 10:00'),changed.columns[2:]] *= -100
    second = consensus_blend(base,changed,spec)
    pd.testing.assert_frame_equal(first.loc[first.date.le('2024-02-01 10:00')],second.loc[second.date.le('2024-02-01 10:00')])


def test_memory_preserves_unavailable_fallback_and_lunch_gap():
    base, components = inputs()
    components.loc[components.date.le('2024-02-01 10:00'),components.columns[2:]] = np.nan
    plain = consensus_blend(base,components,dict(mode='linear'))
    smooth = consensus_blend(base,components,dict(mode='linear',memory=.3))
    pd.testing.assert_frame_equal(plain,smooth)
