"""Read aggregate progress for explicitly named slot-model jobs."""

from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import psutil
from platform_jobs_status import inspect


def run(arguments):
    if len(arguments)%2:
        raise ValueError('Supply state/log pairs')
    records=[]
    for state_path,log_path in zip(arguments[::2],arguments[1::2]):
        record=inspect(state_path)
        months=[]
        for line in Path(log_path).read_text(encoding='utf-8',errors='replace').splitlines():
            if line.startswith('CASE_STARTED '):
                months=[]
            if line.startswith('SLOT_FACTOR_MONTH '):
                item=json.loads(line.removeprefix('SLOT_FACTOR_MONTH '))
                months.append({key:item[key] for key in ('cutoff','trained','training_days','prediction_rows')})
        record.update(completed_months_current_case=len(months),latest_month=months[-1] if months else None)
        records.append(record)
    result={'observed_at':datetime.now(timezone.utc).isoformat(),'available_memory_mb':psutil.virtual_memory().available/2**20,'jobs':records}
    Path('slot_progress.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    run(sys.argv[1:])
