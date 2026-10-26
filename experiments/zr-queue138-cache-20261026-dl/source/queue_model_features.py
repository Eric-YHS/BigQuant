"""Cross-sectional queue inputs shared by training and standalone inference."""

import numpy as np
import pandas as pd


FEATURES=['signed_recovery15','recovery_strength15','quote_stable_fraction15']


def standardize_queue_inputs(frame):
    keys=['date','instrument_id']
    if set(frame)!=set(keys+FEATURES) or frame.duplicated(keys).any():
        raise ValueError('Queue inputs require unique time and instrument keys')
    result=frame[keys+FEATURES].sort_values(keys).reset_index(drop=True).copy()
    result['date']=pd.to_datetime(result.date).dt.as_unit('ns')
    if result.date.dt.tz is not None or result.date.isna().any():
        raise ValueError('Queue input dates must be finite naive timestamps')
    values=result[FEATURES].astype(float)
    if np.isinf(values.to_numpy()).any():raise ValueError('Infinite raw queue model input')
    for index in range(2):
        groups=values.groupby(result.date,sort=False)
        scale=groups.transform('std',ddof=0).replace(0,np.nan)
        values=(values-groups.transform('mean'))/scale
        if index==0:values=values.clip(-3.,3.)
    result[FEATURES]=values.fillna(0).astype(np.float32)
    if not np.isfinite(result[FEATURES].to_numpy()).all():
        raise ValueError('Nonfinite standardized queue input')
    return result
