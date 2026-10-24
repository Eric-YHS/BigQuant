"""Read only this job's aggregate month messages and exact process handle."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import psutil


def run(state_path,log_path):
    state=json.loads(Path(state_path).read_text(encoding='utf-8'))
    months={}
    for line in Path(log_path).read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith('FULL_RANGE_STARTED '):
            months={}
        if line.startswith('CPU_FACTOR_MONTH '):
            try:
                item=json.loads(line.removeprefix('CPU_FACTOR_MONTH '))
            except json.JSONDecodeError:
                continue
            months[item['cutoff']]={key:item[key] for key in ('cutoff','trained','training_rows','training_days','prediction_rows')}
    result=dict(observed_at=datetime.now(timezone.utc).isoformat(),plan_id=state['plan_id'],
                status=state['status'],phase=state.get('phase'),completed_months=len(months),
                latest_month=months[sorted(months)[-1]] if months else None,
                completed_annual_cases=len(state.get('completed',[])))
    try:
        process=psutil.Process(state['pid'])
        same=abs(process.create_time()-state['process_created'])<.01
        result['same_process_alive']=same and process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
        if same:
            result.update(rss_mb=process.memory_info().rss/2**20,cpu_seconds=sum(process.cpu_times()[:2]))
    except psutil.NoSuchProcess:
        result['same_process_alive']=False
    Path('cpu_scope_progress.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
