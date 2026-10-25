"""Authorized-space, one-month aggregate timestamp-grid diagnosis only."""
import argparse
import json
from pathlib import Path

import pandas as pd
from audit_tree_feature_availability import embedded_spec,query_with_retry,SLOTS


def summarize(frame,limit=12):
    frame = frame.copy()
    frame['td'] = pd.to_datetime(frame.td).dt.normalize()
    frame['slot'] = pd.to_datetime(frame.slot)
    frame = frame.loc[frame.slot.dt.strftime('%H%M').isin(SLOTS)]
    days = pd.DatetimeIndex(frame.td.unique()).sort_values()
    grid = pd.DatetimeIndex([d+pd.Timedelta(hours=int(s[:2]),minutes=int(s[2:]))
                            for d in days for s in SLOTS])
    observed = pd.DatetimeIndex(frame.slot.unique()).sort_values()
    obs_ns,grid_ns = observed.as_unit('ns'),grid.as_unit('ns')
    missing,extra = grid_ns.difference(obs_ns),obs_ns.difference(grid_ns)
    counts = pd.Series(observed.strftime('%H:%M:%S')).value_counts().sort_index()
    return dict(observed_dtype=str(observed.dtype),grid_dtype=str(grid.dtype),
                normalized_observed_dtype=str(obs_ns.dtype),normalized_grid_dtype=str(grid_ns.dtype),
                observed_len=len(observed),grid_len=len(grid),day_count=len(days),
                observed_nunique=int(observed.nunique()),grid_nunique=int(grid.nunique()),
                raw_equals=observed.equals(grid),normalized_equals=obs_ns.equals(grid_ns),
                missing_count=len(missing),extra_count=len(extra),
                missing_sample=[str(x) for x in missing[:limit]],
                extra_sample=[str(x) for x in extra[:limit]],
                observed_time_counts={str(k):int(v) for k,v in counts.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bar1m',required=True)
    parser.add_argument('--candidate',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    import re
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*',args.bar1m):
        raise ValueError('Invalid table name')
    spec = embedded_spec(args.candidate)
    sql = f"SELECT s.*, i.instrument FROM ({spec['sql'].replace('__BAR__',args.bar1m)}) s LEFT JOIN all_instruments i USING (instrument_id)"
    import dai
    frame = query_with_retry(dai.query,sql,['2021-01-01 00:00:00','2021-01-31 23:59:59'])
    summary = summarize(frame)
    Path(args.output).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary))
