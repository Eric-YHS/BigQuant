"""Validate the historical risk-data boundary of a selected parameter set."""

import pandas as pd


def validate_residual_snapshot(snapshot):
    if snapshot is None:
        return None
    source=pd.Timestamp(snapshot['latest_risk_source'])
    origin=pd.Timestamp(snapshot['latest_origin'])
    endpoint=pd.Timestamp(snapshot['latest_endpoint'])
    cutoff=pd.Timestamp(snapshot['cutoff'])
    if not source<origin.normalize() or not origin<endpoint<cutoff:
        raise ValueError('Residual training includes an ineligible risk or return timestamp')
    return snapshot
