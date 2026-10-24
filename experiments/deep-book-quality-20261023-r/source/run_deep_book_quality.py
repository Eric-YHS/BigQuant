"""Audit aggregate deep-quote consistency inside the authorized competition space."""

import hashlib
import json
import os
from pathlib import Path
import re
import time


def quality_sql(table, year):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*', table):
        raise ValueError('Invalid table identifier')
    if year not in range(2021, 2026):
        raise ValueError('Invalid research year')
    conditions = []
    for side in ('bid', 'ask'):
        for level in range(4, 11):
            price, volume = f'{side}_price{level}', f'{side}_volume{level}'
            wrong_order = f'{price} > bid_price1' if side == 'bid' else f'{price} < ask_price1'
            conditions.append((f'{side}{level}', f'({volume}>0 AND ({price} IS NULL OR {price}<=0 OR NOT isfinite(CAST({price} AS DOUBLE)) OR {wrong_order}))'))
    fields = ['COUNT(*) AS eligible_minutes']
    fields += [f'SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS inconsistent_{name}' for name, condition in conditions]
    fields += ['SUM(CASE WHEN ' + ' OR '.join(condition for _, condition in conditions) + ' THEN 1 ELSE 0 END) AS inconsistent_any']
    far_sum = '+'.join(f'CAST({side}_volume{i} AS DOUBLE)' for side in ('bid', 'ask') for i in range(4, 11))
    fields += [f'SUM(CASE WHEN ({far_sum})=0 THEN 1 ELSE 0 END) AS empty_far_book']
    validity = ' AND '.join(f'{side}_volume{i} {">" if i == 1 else ">="} 0'
                            for side in ('bid', 'ask') for i in range(1, 11))
    return f"""SELECT {', '.join(fields)} FROM {table}
WHERE date >= TIMESTAMP '{year}-01-01 00:00:00'
  AND date <= TIMESTAMP '{year}-12-{30 if year == 2025 else 31} 23:59:59'
  AND ((strftime(date,'%H:%M:%S')>'09:30:00' AND strftime(date,'%H:%M:%S')<'11:30:00')
    OR (strftime(date,'%H:%M:%S')>'13:00:00' AND strftime(date,'%H:%M:%S')<'15:00:00'))
  AND bid_price1>0 AND ask_price1>=bid_price1
  AND isfinite(CAST(bid_price1 AS DOUBLE)) AND isfinite(CAST(ask_price1 AS DOUBLE))
  AND {validity}"""


def run(datasources):
    import dai
    import psutil
    from run_platform_validation import recoverable, save, stamp

    target = Path('deep-book-quality-20261023-r.state.json')
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    state = json.loads(target.read_text(encoding='utf-8')) if target.exists() else {'years': []}
    if state.get('script_sha256', digest) != digest:
        raise ValueError('Audit code changed; register a new version')
    previous = state.get('pid')
    if previous and psutil.pid_exists(previous):
        process = psutil.Process(previous)
        if process.is_running() and process.status() != psutil.STATUS_ZOMBIE and abs(process.create_time()-state.get('process_created',0))<.01:
            raise RuntimeError('Audit process is alive; observe it')
    state.update(plan_id='deep-book-quality-20261023-r', script_sha256=digest, status='running',
                 pid=os.getpid(), process_created=psutil.Process().create_time(),
                 scope='continuous_quotes_with_valid_volume_fields_before_pool_alignment', updated_at=stamp())
    save(target, state)
    try:
        for year in range(2021, 2026):
            if any(record['year'] == year for record in state['years']):
                continue
            state.update(current_case=str(year), updated_at=stamp())
            save(target, state)
            attempt = 0
            while True:
                try:
                    frame = dai.query(quality_sql(datasources['bar1m'], year), compression=False).df()
                    break
                except Exception as error:
                    if not recoverable(error):
                        raise
                    attempt += 1
                    time.sleep(min(30, 2**min(attempt, 5)))
            state['years'].append(dict(year=year, counts={key: int(value) for key, value in frame.iloc[0].items()}))
            state.update(updated_at=stamp())
            save(target, state)
            print('QUALITY_YEAR_COMPLETE', year, flush=True)
        state.update(status='complete', current_case=None, updated_at=stamp())
        save(target, state)
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error), updated_at=stamp())
        save(target, state)
        raise


if __name__ == '__main__':
    run({'bar1m': 'cpt_gifp_2026_stock_bar1m'})
