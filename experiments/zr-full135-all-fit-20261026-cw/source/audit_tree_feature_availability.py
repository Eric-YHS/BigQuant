"""Rebuild shared-model feature availability in the authorized GIFP space.

Only aggregate monthly counts are written. Minute/slot data stay in memory in
that space. This audits the existing 135-feature selection, without fitting or
redefining a model. Run heavy workloads sequentially with the other research.
"""

import argparse
import ast
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

PLAN_ID = 'tree-feature-audit-20261025-bv'
SLOTS = ['0945','1000','1015','1030','1045','1100','1115','1130',
         '1315','1330','1345','1400','1415','1430','1445','1500']
KEEP64 = {'a','c','c_slot','o','hi','lo','pc','adj_slot','c_m1','c_m3','c_m5','c_m10',
          'a_l5','a_f5','buy_a','sell_a','mid_first','mid_last','max_size','buy_l5',
          'sell_l5','a_l2','v_l2'} | {f'cl{k}' for k in range(11)} | {
              f'am{k}' for k in range(5)} | {f'bs{k}' for k in range(3)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def embedded_spec(path):
    nb = json.loads(Path(path).read_text(encoding='utf-8'))
    code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    main = next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef)
                and n.name=='tree_components_main')
    assignments = {n.targets[0].id:n.value for n in main.body if isinstance(n,ast.Assign)
                   and isinstance(n.targets[0],ast.Name)}
    panel = next(n for n in main.body if isinstance(n,ast.ClassDef) and n.name=='_Panel')
    namespace = {'np':np}
    exec(compile(ast.Module(body=[panel],type_ignores=[]),'embedded-panel','exec'),namespace)
    return dict(sql=ast.literal_eval(assignments['SLOT_SQL']),
                actual_features=ast.literal_eval(assignments['FEATURES']),
                panel_class=namespace['_Panel'])


def monthly_windows(start,end):
    start,end = pd.Timestamp(start).normalize(),pd.Timestamp(end).normalize()
    if start > end:
        raise ValueError('Start exceeds end')
    cursor = start
    while cursor <= end:
        last = min(cursor + pd.offsets.MonthEnd(0),end)
        yield cursor,last
        cursor = last + pd.Timedelta(days=1)


def normalize_training_storage(frame):
    """Match build_panel3.py precision before feat.base_series is called."""
    frame = frame.copy()
    for column in frame:
        if frame[column].dtype == np.dtype('float64') and column not in KEEP64:
            frame[column] = frame[column].astype('float32')
    return frame


def grid_diagnostic(observed,grid,limit=12):
    observed_ns,grid_ns = observed.as_unit('ns'),grid.as_unit('ns')
    missing,extra = grid_ns.difference(observed_ns),observed_ns.difference(grid_ns)
    times = pd.Series(observed.strftime('%H:%M:%S')).value_counts().sort_index()
    return dict(observed_dtype=str(observed.dtype),grid_dtype=str(grid.dtype),
                observed_len=len(observed),grid_len=len(grid),
                observed_nunique=int(observed.nunique()),grid_nunique=int(grid.nunique()),
                observed_day_count=int(observed.normalize().nunique()),
                raw_equals=observed.equals(grid),normalized_equals=observed_ns.equals(grid_ns),
                missing_count=len(missing),extra_count=len(extra),
                missing_sample=[str(x) for x in missing[:limit]],
                extra_sample=[str(x) for x in extra[:limit]],
                observed_time_counts={str(k):int(v) for k,v in times.items()})


def count_window(frame,first,last,spec,factory,origin):
    frame = normalize_training_storage(frame)
    frame['instrument'] = frame.instrument.astype(str)
    frame['td'] = pd.to_datetime(frame.td).dt.normalize()
    frame['slot'] = pd.to_datetime(frame.slot)
    frame = frame.loc[frame.slot.dt.strftime('%H%M').isin(SLOTS)].copy()
    if frame.duplicated(['slot','instrument']).any():
        raise ValueError('Duplicate slot/instrument in rebuilt training panel')
    if frame.empty:
        raise ValueError('No aggregate slots')
    days = pd.DatetimeIndex(frame.td.unique()).sort_values()
    grid = pd.DatetimeIndex([d+pd.Timedelta(hours=int(s[:2]),minutes=int(s[2:]))
                             for d in days for s in SLOTS])
    # Original training Panel uses unique observed slots, not an inserted grid.
    # Require equality before using the inference Panel implementation.
    observed = pd.DatetimeIndex(frame.slot.unique()).sort_values()
    # DatetimeIndex.equals also compares units: DAI may return datetime64[us],
    # whereas the constructed grid is ns. Canonicalize units, not timestamps.
    if not observed.as_unit('ns').equals(grid.as_unit('ns')):
        raise ValueError('Observed slots differ from original complete 16-slot grid: '+
                         json.dumps(grid_diagnostic(observed,grid),sort_keys=True))
    grid = grid.as_unit('ns')
    panel = spec['panel_class']()
    panel.S,panel.slots = frame,np.asarray(grid.values)
    panel.inst = np.sort(frame.instrument.unique())
    panel.T,panel.N = len(grid),len(panel.inst)
    panel.ti = np.searchsorted(panel.slots,frame.slot.to_numpy())
    panel.ci = np.searchsorted(panel.inst,frame.instrument.to_numpy())
    present = np.zeros((panel.T,panel.N),dtype=bool)
    present[panel.ti,panel.ci] = True
    rows = (grid.normalize() >= pd.Timestamp(first)) & (grid.normalize() <= pd.Timestamp(last))
    first_row = int(np.flatnonzero(rows)[0]) if rows.any() else 0
    # The longest dependency is 80 slots, including same-slot 5-day history.
    if pd.Timestamp(first) > pd.Timestamp(origin) and first_row < 80:
        raise ValueError('Insufficient observed trading slots in 60-day warmup')
    selected = present & rows[:,None]
    count = int(selected.sum())
    if not count:
        raise ValueError('No target rows')
    features = factory(panel)
    counts = {k:int(np.isfinite(value[selected]).sum()) for k,value in features.items()}
    return dict(start=str(pd.Timestamp(first).date()),end=str(pd.Timestamp(last).date()),
                present_rows=count,sections=int(rows.sum()),warmup_slots=first_row,
                finite_counts=counts,feature_names=list(features))


def summarize(months,actual):
    scopes = {}
    for name,year in [('all_panel',None),('2024',2024),('2025',2025),('2026',2026)]:
        selected = [m for m in months if year is None or pd.Timestamp(m['start']).year < year]
        total = sum(m['present_rows'] for m in selected)
        keys = months[0]['feature_names'] if months else []
        counts = {k:sum(m['finite_counts'][k] for m in selected) for k in keys}
        rates = {k:(v/total if total else None) for k,v in counts.items()}
        names = [k for k in keys if total and rates[k] > .9]
        scopes[name] = dict(present_rows=total,finite_counts=counts,finite_rates=rates,
                            selected_feature_names=names,selected_order_matches_actual=names==actual,
                            omitted_actual_features=[k for k in actual if k not in names],
                            additionally_selected_features=[k for k in names if k not in actual])
    return scopes


def recoverable(error):
    combined = type(error).__name__.lower()+' '+str(error).lower()
    if any(word in combined for word in ['permission','authentication','invalid argument',
                                         'syntax error','binder error','not found']):
        return False
    if isinstance(error,(TimeoutError,ConnectionError)):
        return True
    if any(word in combined for word in ['timeout','timed out','connection reset','connection aborted',
                 'connection closed','temporarily unavailable','service unavailable','overloaded',
                 'rate limit','ratelimit','interrupted stream','chunkedencodingerror','remotedisconnected']):
        return True
    return bool(re.search(r'\b(408|409|425|429|5\d\d)\b',combined)
                and any(word in combined for word in ['http','status','server error','upstream']))


def query_with_retry(query,sql,bounds):
    attempt = 0
    while True:
        try:
            return query(sql,filters={'date':bounds},compression=False).df()
        except Exception as exc:
            if not recoverable(exc):
                raise
            delay = min(2**min(attempt,5),30)
            attempt += 1
            print(json.dumps(dict(event='recoverable_query_retry',attempt=attempt,wait_seconds=delay,
                                  error_type=type(exc).__name__)),flush=True)
            time.sleep(delay)


def window_frame(cache,query,sql,first,last,origin):
    """Reuse past aggregate months in RAM, querying only newly needed months.

    SQL always runs on complete calendar months as in original panel creation;
    its minute lag is partitioned by instrument/day. Day clipping after SQL
    cannot change retained daily aggregates. Old rows are never needed again
    because both target and warmup boundaries move forward.
    """
    warmup = max(pd.Timestamp(origin),pd.Timestamp(first)-pd.Timedelta(days=60))
    month_floor = warmup.replace(day=1)
    for key in list(cache):
        if key < month_floor:
            del cache[key]
    new_queries = 0
    for qfirst,qlast in monthly_windows(month_floor,last):
        if qfirst not in cache:
            raw = query_with_retry(query,sql,[qfirst.strftime('%Y-%m-%d 00:00:00'),
                                            qlast.strftime('%Y-%m-%d 23:59:59')])
            raw['td'] = pd.to_datetime(raw.td).dt.normalize()
            cache[qfirst] = raw
            new_queries += 1
        raw = cache[qfirst]
        keep = raw.td.ge(warmup) & raw.td.le(last)
        if not keep.all():
            cache[qfirst] = raw.loc[keep].copy()
    return pd.concat(list(cache.values()),ignore_index=True),new_queries


def run(datasources,candidate,feature_source,output,start='2021-01-01',end='2025-12-31',query=None):
    if start != '2021-01-01' or end != '2025-12-31':
        raise ValueError('Audit requires the original 2021-2025 construction range')
    bar = datasources['bar1m']
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*',bar):
        raise ValueError('Invalid authorized table identifier')
    if query is None:
        import dai
        query = dai.query
    spec = embedded_spec(candidate)
    module_spec = importlib.util.spec_from_file_location('shared_feature_factory',feature_source)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    fingerprint = dict(candidate_sha256=sha(candidate),feature_source_sha256=sha(feature_source),
                       script_sha256=sha(__file__),bar1m=bar,start=start,end=end)
    output = Path(output)
    state = dict(plan_id=PLAN_ID,provenance=fingerprint,status='running',months=[],
                 actual_features=spec['actual_features'],equivalence={
                     'mask':'raw observed slot/instrument presence, before label validity and pool join',
                     'precision':'build_panel3 KEEP64 and float32 conversions',
                     'timestamp_units':'strict grid equality after ns canonicalization; missing slots still fail',
                     'history':'60 calendar days, floored at original 2021-01-01 start',
                     'scope':'reconstruction in current authorized account; original teammate panel unavailable',
                     'limitations':['Floating point cumulative sums restart in each chunk.',
                                    'Original panel bytes and data-vintage equality are unavailable.',
                                    'c_slot/adj_slot label patch is not reproduced; neither is used by base_series.']})
    if output.exists():
        old = json.loads(output.read_text(encoding='utf-8'))
        if old['provenance'] != fingerprint:
            raise ValueError('Resume fingerprint mismatch')
        state = old
    done = {m['start'] for m in state['months']}
    cache = {}
    sql = f"SELECT s.*, i.instrument FROM ({spec['sql'].replace('__BAR__',bar)}) s LEFT JOIN all_instruments i USING (instrument_id)"
    for first,last in monthly_windows(start,end):
        if str(first.date()) in done:
            continue
        frame,new_queries = window_frame(cache,query,sql,first,last,start)
        month = count_window(frame,first,last,spec,module.base_series,start)
        month['new_month_queries'] = new_queries
        month['cached_aggregate_rows'] = sum(len(value) for value in cache.values())
        if len(month['feature_names']) != 136 or 'abuy_l5' not in month['feature_names']:
            raise ValueError('Expected original 136 feature catalogue including abuy_l5')
        state['months'].append(month)
        state['scopes'] = summarize(state['months'],spec['actual_features'])
        state['status'] = 'complete' if len(state['months']) == 60 else 'running'
        state['all_prefix_lists_match'] = all(state['scopes'][str(y)]['selected_order_matches_actual']
                                               for y in [2024,2025,2026]) if state['status']=='complete' else None
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary = output.with_suffix(output.suffix+'.tmp')
        temporary.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(output)
        print(json.dumps(dict(month=month['start'],months=len(state['months']),status=state['status'])),flush=True)
        del frame
        gc.collect()
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bar1m',required=True)
    parser.add_argument('--candidate',required=True)
    parser.add_argument('--feature-source',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    run({'bar1m':args.bar1m},args.candidate,args.feature_source,args.output)
