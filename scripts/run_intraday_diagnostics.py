"""Retrospective annual and clock-time rank IC; retain all stock rows in BigQuant."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time


def clock_time_inference(sections, slots, infer, settings):
    import pandas as pd

    if sections.date.duplicated().any():
        raise ValueError('Expected unique section timestamps')
    records = []
    for slot in slots:
        part = sections.loc[sections.date.dt.strftime('%H:%M').eq(slot)].sort_values('date')
        values = pd.Series(part.rank_ic.to_numpy(), index=part.date.dt.normalize())
        record = dict(time=slot, days=len(values), min_names=int(part.names.min()) if len(part) else None)
        if len(values) >= 20:
            record.update(status='estimated', inference=infer(values, settings['block_trading_days'],
                         settings['bootstrap_samples'], settings['seed']))
        else:
            record.update(status='insufficient_days')
        records.append(record)
    return records


def run(plan_path='intraday_diagnostics_plan.json'):
    import dai
    import pandas as pd
    import psutil
    from factor_statistics import daily_rank_ic, inference
    from run_platform_validation import load_entry, recoverable, save, stamp
    from threadpoolctl import threadpool_limits

    plan_file = Path(plan_path)
    plan = json.loads(plan_file.read_text(encoding='utf-8'))
    digest = hashlib.sha256(plan_file.read_bytes()).hexdigest()
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    statistics_hash = hashlib.sha256(Path('factor_statistics.py').read_bytes()).hexdigest()
    namespace, notebook_hash = load_entry(Path(plan['notebook']))
    target = Path(plan['plan_id'] + '.state.json')
    state = json.loads(target.read_text(encoding='utf-8')) if target.exists() else {'years': []}
    fingerprints = dict(plan_sha256=digest, script_sha256=source_hash,
                        statistics_sha256=statistics_hash, notebook_sha256=notebook_hash)
    for key, value in fingerprints.items():
        if key in state and state[key] != value:
            raise ValueError('Diagnostic inputs changed; register a new plan')
    previous_pid = state.get('pid')
    if previous_pid and psutil.pid_exists(previous_pid):
        process = psutil.Process(previous_pid)
        if process.is_running() and process.status() != psutil.STATUS_ZOMBIE and abs(process.create_time() - state.get('process_created', 0)) < .01:
            raise RuntimeError('Recorded diagnostic process is alive; observe it')
    state.update(fingerprints, plan_id=plan['plan_id'], status='running', pid=os.getpid(),
                 process_created=psutil.Process().create_time(), experiment=plan['experiment'],
                 scope='raw_spearman_before_official_residualization', label_usage='retrospective_evaluation_only',
                 settings=plan['settings'], updated_at=stamp())
    save(target, state)
    def update(**values):
        state.update(values, updated_at=stamp())
        save(target, state)
    def retry(function):
        attempt = 0
        while True:
            try:
                return function()
            except Exception as error:
                if not recoverable(error):
                    raise
                attempt += 1
                delay = min(30, 2 ** min(attempt, 5))
                update(phase='transient_retry', retry=attempt, error_type=type(error).__name__)
                print('TRANSIENT_RETRY', type(error).__name__, delay, flush=True)
                time.sleep(delay)
    try:
        with threadpool_limits(limits=1):
            for case in plan['years']:
                if any(item['year'] == case['year'] for item in state['years']):
                    continue
                update(current_case=f"{plan['experiment']}-{case['year']}", phase='factor')
                factor = retry(lambda: namespace['main']({'bar1m': 'cpt_gifp_2026_stock_bar1m'}, case['start'], case['end']))
                update(phase='labels')
                labels = retry(lambda: dai.query('SELECT date, instrument, return_rate FROM cpt_gifp_2026_return',
                               filters={'date': [case['start'], case['end']]}, compression=False).df())
                labels['date'] = pd.to_datetime(labels.date)
                settings = plan['settings']
                sections, daily = daily_rank_ic(factor, labels, settings['min_names'], settings['min_sections_per_day'])
                record = dict(year=case['year'], sections=len(sections),
                              annual=inference(daily, settings['block_trading_days'], settings['bootstrap_samples'], settings['seed']),
                              time_of_day=clock_time_inference(sections, namespace['SECTION_TIMES'], inference, settings))
                state['years'].append(record)
                update(phase='year_complete')
                print('YEAR_COMPLETED', case['year'], len(sections), flush=True)
                del factor, labels, sections, daily
        update(status='complete', current_case=None, phase='complete')
    except Exception as error:
        update(status='failed', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else 'intraday_diagnostics_plan.json')
