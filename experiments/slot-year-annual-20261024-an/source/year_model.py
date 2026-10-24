"""Select only model parameters whose training endpoints precede prediction."""

import numpy as np
import pandas as pd

from .slot_model import FEATURES,fit_slot_weights as _rolling_fit_slot_weights


YEAR_PARAMETERS = {'snapshots':[]}


def choose_year_snapshot(cutoff, parameters=None):
    parameters=YEAR_PARAMETERS if parameters is None else parameters
    cutoff=pd.Timestamp(cutoff)
    eligible=[snapshot for snapshot in parameters['snapshots'] if pd.Timestamp(snapshot['cutoff'])<=cutoff]
    if not eligible:
        return None
    selected=max(eligible,key=lambda snapshot:pd.Timestamp(snapshot['cutoff']))
    boundary=pd.Timestamp(selected['cutoff'])
    if not pd.Timestamp(selected['latest_origin'])<pd.Timestamp(selected['latest_endpoint'])<boundary<=cutoff:
        raise ValueError('An ineligible prefix model reached prediction')
    weights=np.asarray(selected['weights'],dtype=float)
    counts=np.asarray(selected['slot_training_sections'])
    if weights.shape!=(16,len(FEATURES)) or not np.isfinite(weights).all() or counts.shape!=(16,) or (counts<20).any():
        raise ValueError('Malformed prefix parameter set')
    return selected


def fit_slot_weights(features,prices,calendar,cutoff,columns=FEATURES,min_names=180,min_days=20,ridge=50.):
    selected=choose_year_snapshot(cutoff)
    if selected is None:
        weights,audit=_rolling_fit_slot_weights(features,prices,calendar,cutoff,columns,min_names,min_days,ridge)
        audit.update(history_kind='rolling',snapshot_cutoff=None)
        return weights,audit
    if tuple(columns)!=tuple(FEATURES):
        raise ValueError('Prefix model feature order differs')
    audit=dict(cutoff=str(pd.Timestamp(cutoff)),training_rows=selected['training_rows'],
               training_days=selected['training_days'],trained=True,trained_slots=list(range(16)),feature_count=len(FEATURES),
               slot_training_sections=selected['slot_training_sections'],latest_origin=selected['latest_origin'],
               latest_endpoint=selected['latest_endpoint'],history_kind='year_prefix',snapshot_cutoff=selected['cutoff'])
    return np.asarray(selected['weights'],dtype=float),audit
