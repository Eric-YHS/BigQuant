"""Retain a small amount of the immediately preceding factor state."""

import numpy as np
import pandas as pd


def one_slot_memory(frame,weight=.15):
    if not 0<=weight<1:
        raise ValueError('Memory weight must be in [0,1)')
    result=frame.sort_values(['instrument','date']).copy()
    grouped=result.groupby('instrument',sort=False)
    previous=grouped.factor.shift(1)
    gap=result.date-grouped.date.shift(1)
    valid=gap.eq(pd.Timedelta(minutes=15)) & np.isfinite(previous)
    result.loc[valid,'factor']=(1-weight)*result.loc[valid,'factor']+weight*previous.loc[valid]
    return result.sort_values(['date','instrument']).reset_index(drop=True)


def memory_main(base,datasources,start_date,end_date,weight=.15):
    start=pd.Timestamp(start_date)
    result=base(datasources,start_date,end_date)
    audits=dict(result.attrs)
    # Warm the first requested day's preceding slot for intraday requests.
    first=result.date.min()
    if first.normalize()==start.normalize() and first.strftime('%H:%M')>'09:45' and start>start.normalize():
        history=base(datasources,start.normalize(),start-pd.Timedelta(microseconds=1))
        result=pd.concat([history,result],ignore_index=True)
    result=one_slot_memory(result,weight)
    result=result.loc[result.date.ge(start)].reset_index(drop=True)
    result.attrs=audits
    return result
