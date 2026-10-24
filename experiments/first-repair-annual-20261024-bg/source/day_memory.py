"""Calculate a complete first-day context before trimming an intraday request."""

from copy import deepcopy
import pandas as pd
from .slot_memory import one_slot_memory


def day_memory_main(base,datasources,start_date,end_date,weight=.15):
    start=pd.Timestamp(start_date)
    result=base(datasources,start.normalize(),end_date)
    attributes=dict(result.attrs)
    counts=attributes.pop('model_prediction_counts')
    audits=deepcopy(attributes['year_model_audit'])
    selected=counts.loc[counts.index>=start]
    for month in audits:
        cutoff=pd.Timestamp(month['cutoff'])
        boundary=cutoff+pd.offsets.MonthBegin(1)
        month['prediction_rows']=int(selected.loc[(selected.index>=cutoff)&(selected.index<boundary)].sum())
    attributes['year_model_audit']=audits
    result.attrs={}
    result=one_slot_memory(result,weight)
    result=result.loc[result.date.ge(start)].reset_index(drop=True)
    result.attrs=attributes
    return result
