"""Fit microstructure coefficients after removing dated risk controls."""

import numpy as np
import pandas as pd


RISK_STYLES = ('SIZE','BETA','MOMENTUM','RESVOL','SIZENL','BTOP','LIQUIDTY',
               'EARNYILD','GROWTH','LEVERAGE')


def lag_training_exposures(exposures, calendar, lag=2):
    if not isinstance(lag,int) or lag<1:
        raise ValueError('Exposure lag must be a positive number of market days')
    days=pd.DatetimeIndex(calendar).normalize().unique().sort_values()
    frame=exposures.copy()
    frame['risk_source_date']=pd.to_datetime(frame['date']).dt.normalize()
    if frame.duplicated(['risk_source_date','instrument']).any():
        raise ValueError('Duplicate daily exposure key')
    mapping=pd.Series(days[lag:],index=days[:-lag]) if len(days)>lag else pd.Series(dtype='datetime64[ns]')
    frame['origin_day']=frame.risk_source_date.map(mapping)
    return frame.dropna(subset=['origin_day']).drop(columns=['date']).reset_index(drop=True)


def fit_residual_section(frame, exposures, columns, ridge=50., min_names=180):
    if frame.date.nunique()!=1 or frame.instrument.duplicated().any():
        raise ValueError('Expected one unique stock cross section')
    date=pd.Timestamp(frame.date.iloc[0])
    risk=exposures.loc[exposures.origin_day.eq(date.normalize())]
    joined=frame.merge(risk,on='instrument',how='inner',validate='one_to_one')
    fields=list(RISK_STYLES)+list(columns)+['return_value']
    good=np.isfinite(joined[fields].to_numpy(dtype=np.float64)).all(axis=1)
    good &= joined.industry_level1_code.notna().to_numpy()
    joined=joined.loc[good].copy()
    if len(joined)<min_names:
        return None,dict(rows=len(joined),eligible=False)
    if not joined.risk_source_date.lt(date.normalize()).all():
        raise ValueError('Risk exposure is not earlier than the factor origin')
    matrix=joined[list(columns)].to_numpy(dtype=np.float64)
    target=joined.return_value.to_numpy(dtype=np.float64)
    target=(target-target.mean())/max(target.std(),1e-12)
    target=np.clip(target,-3.,3.)
    target=(target-target.mean())/max(target.std(),1e-12)
    target=np.clip(target,-3.,3.)
    styles=joined[list(RISK_STYLES)].to_numpy(dtype=np.float64)
    scale=styles.std(axis=0)
    styles=(styles-styles.mean(axis=0))/np.where(scale>1e-12,scale,1.)
    industries=pd.get_dummies(joined.industry_level1_code.astype(str),drop_first=True,dtype=float).to_numpy()
    controls=np.column_stack((np.ones(len(joined)),styles,industries))
    values=np.column_stack((matrix,target))
    fitted=np.linalg.lstsq(controls,values,rcond=1e-10)[0]
    residual=values-controls@fitted
    x,y=residual[:,:-1],residual[:,-1]
    beta=np.linalg.solve(x.T@x+ridge*np.eye(len(columns)),x.T@y)
    if not np.isfinite(beta).all():
        raise ValueError('Nonfinite residual regression coefficient')
    audit=dict(rows=len(joined),eligible=True,latest_risk_source=str(joined.risk_source_date.max()),
               control_count=controls.shape[1],control_rank=int(np.linalg.matrix_rank(controls)))
    return beta,audit
