"""Combine independently dated parameter estimates with explicit component audits."""

from copy import deepcopy

import numpy as np
import pandas as pd


def mix_prefix_snapshots(raw,residual,weight=.5):
    if not 0<weight<1 or len(raw)!=len(residual):
        raise ValueError('Invalid prefix combination')
    output=[]
    for first,second in zip(raw,residual):
        if first['cutoff']!=second['cutoff']:
            raise ValueError('Prefix dates differ')
        cutoff=pd.Timestamp(first['cutoff'])
        for item in (first,second):
            if not pd.Timestamp(item['latest_origin'])<pd.Timestamp(item['latest_endpoint'])<cutoff:
                raise ValueError('An input prefix uses future returns')
        if not pd.Timestamp(second['latest_risk_source'])<pd.Timestamp(second['latest_origin']).normalize():
            raise ValueError('An input prefix uses future risk data')
        a,b=np.asarray(first['weights']),np.asarray(second['weights'])
        if a.shape!=(16,48) or b.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Invalid input coefficient arrays')
        if first['training_rows']<second['training_rows'] or np.any(np.asarray(first['slot_training_sections'])<np.asarray(second['slot_training_sections'])):
            raise ValueError('Residual fitting rows are outside the raw fitting coverage')
        mixed=deepcopy(first)
        mixed['weights']=((1-weight)*a+weight*b).tolist()
        mixed['latest_risk_source']=second['latest_risk_source']
        mixed['component_training']={name:{key:value for key,value in item.items() if key!='weights'}
                                     for name,item in [('raw',first),('residual',second)]}
        output.append(mixed)
    return output
