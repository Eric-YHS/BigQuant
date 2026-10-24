import numpy as np
import pandas as pd
import pytest

from gifp_factor.residual_training import RISK_STYLES,fit_residual_section,lag_training_exposures
from gifp_factor.residual_entry import validate_residual_snapshot


def sample():
    rng=np.random.default_rng(13)
    count=220
    names=[str(i) for i in range(count)]
    risk=pd.DataFrame(dict(date=pd.Timestamp('2024-01-02'),instrument=names,
                           industry_level1_code=np.where(np.arange(count)%2,'A','B')))
    for name in RISK_STYLES:
        risk[name]=rng.normal(size=count)
    risk=lag_training_exposures(risk,pd.bdate_range('2024-01-02',periods=5),2)
    frame=pd.DataFrame(dict(date=pd.Timestamp('2024-01-04 10:00'),instrument=names,
                            x=rng.normal(size=count)+2*risk.SIZE,
                            return_value=rng.normal(size=count)+3*risk.SIZE))
    return frame,risk


def test_risk_mapping_uses_market_days_across_weekend():
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2024-01-05']),instrument=['A']))
    actual=lag_training_exposures(frame,pd.to_datetime(['2024-01-05','2024-01-08','2024-01-09']),2)
    assert actual.origin_day.iloc[0]==pd.Timestamp('2024-01-09')
    assert actual.risk_source_date.iloc[0]==pd.Timestamp('2024-01-05')


def test_residual_ridge_matches_explicit_projection():
    frame,risk=sample()
    beta,audit=fit_residual_section(frame,risk,['x'])
    c=np.column_stack((np.ones(len(frame)),risk[list(RISK_STYLES)].to_numpy(),
                       pd.get_dummies(risk.industry_level1_code,drop_first=True,dtype=float)))
    y=frame.return_value.to_numpy()
    for _ in range(2):
        y=np.clip((y-y.mean())/y.std(),-3,3)
    values=np.column_stack((frame.x,y))
    z=values-c@np.linalg.lstsq(c,values,rcond=1e-10)[0]
    expected=np.linalg.solve(z[:,:1].T@z[:,:1]+50*np.eye(1),z[:,:1].T@z[:,1])
    np.testing.assert_allclose(beta,expected,atol=1e-10)
    assert audit['latest_risk_source']=='2024-01-02 00:00:00'


def test_future_exposure_rows_cannot_change_past_section():
    frame,risk=sample()
    expected,_=fit_residual_section(frame,risk,['x'])
    future=risk.copy()
    future['origin_day']=pd.Timestamp('2024-02-01')
    future['risk_source_date']=pd.Timestamp('2024-01-30')
    future[list(RISK_STYLES)]=1e10
    actual,_=fit_residual_section(frame,pd.concat([risk,future]),['x'])
    np.testing.assert_array_equal(actual,expected)


def test_same_day_risk_is_rejected():
    frame,risk=sample()
    risk['risk_source_date']=pd.Timestamp('2024-01-04')
    with pytest.raises(ValueError,match='earlier'):
        fit_residual_section(frame,risk,['x'])


def test_missing_exposure_coverage_skips_the_training_section():
    frame,risk=sample()
    beta,audit=fit_residual_section(frame,risk.iloc[:170],['x'])
    assert beta is None and audit==dict(rows=170,eligible=False)


def test_duplicate_exposure_rows_are_rejected():
    frame=pd.DataFrame(dict(date=pd.to_datetime(['2024-01-05']*2),instrument=['A','A']))
    with pytest.raises(ValueError,match='Duplicate'):
        lag_training_exposures(frame,pd.bdate_range('2024-01-01',periods=10))


def test_runtime_snapshot_rejects_future_risk_data():
    snapshot=dict(cutoff='2024-01-01',latest_origin='2023-12-28 15:00:00',
                  latest_endpoint='2023-12-29 15:00:00',latest_risk_source='2023-12-26')
    assert validate_residual_snapshot(snapshot)==snapshot
    snapshot['latest_risk_source']='2023-12-28'
    with pytest.raises(ValueError,match='ineligible'):
        validate_residual_snapshot(snapshot)
    assert validate_residual_snapshot(None) is None


def residual_namespace(identity='M009'):
    import json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/f'notebooks/candidates/{identity}/factor.ipynb'
    notebook=json.loads(path.read_text(encoding='utf-8'))
    namespace={'__name__':'factor_loader'}
    exec(compile(''.join(notebook['cells'][1]['source']),identity,'exec'),namespace)
    return namespace


@pytest.mark.parametrize('identity',['M009','M010','M012','M013','M016'])
def test_embedded_residual_predictions_ignore_future_parameter_mutations(identity):
    namespace=residual_namespace(identity)
    rng=np.random.default_rng(21)
    frame=pd.DataFrame({name:rng.normal(size=360) for name in namespace['FEATURES']})
    frame['date']=np.repeat(pd.to_datetime(['2024-06-03 10:00','2024-06-03 11:30']),180)
    frame['instrument']=[str(i) for i in range(180)]*2
    frame['fallback']=0.
    frame['closing_quote']=rng.normal(size=len(frame))
    weights,audit=namespace['fit_slot_weights'](None,None,None,'2024-06-01')
    expected=namespace['predict_slot_month'](frame,weights,audit,'2024-06-01','2024-06-30')
    for snapshot in namespace['YEAR_PARAMETERS']['snapshots']:
        if snapshot['cutoff']>'2024-06-01':
            snapshot['weights']=np.full((16,48),1e10).tolist()
            snapshot['latest_risk_source']='2030-01-01'
    weights,repeated=namespace['fit_slot_weights'](None,None,None,'2024-06-01')
    actual=namespace['predict_slot_month'](frame,weights,repeated,'2024-06-01','2024-06-30')
    pd.testing.assert_frame_equal(actual,expected)
    assert repeated==audit


@pytest.mark.parametrize('identity',['M009','M010','M012','M013','M016'])
def test_embedded_residual_entry_checks_selected_risk_timestamp(identity):
    namespace=residual_namespace(identity)
    selected=namespace['choose_year_snapshot']('2024-06-01')
    selected['latest_risk_source']=selected['cutoff']
    with pytest.raises(ValueError,match='ineligible'):
        namespace['fit_slot_weights'](None,None,None,'2024-06-01')
