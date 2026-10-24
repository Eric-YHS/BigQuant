"""Inspect only explicitly named research jobs and their exact process handles."""

import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import psutil


def inspect(path):
    state=json.loads(Path(path).read_text(encoding='utf-8'))
    result={key:state.get(key) for key in ('plan_id','status','pid','process_created','current_case','phase','updated_at')}
    result['completed_cases']=len(state.get('completed',[]))
    try:
        process=psutil.Process(state['pid'])
        same=abs(process.create_time()-state['process_created'])<.01
        result['same_process_alive']=same and process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
        if same:
            result.update(process_status=process.status(),rss_mb=process.memory_info().rss/2**20,
                          cpu_seconds=sum(process.cpu_times()[:2]))
    except psutil.NoSuchProcess:
        result['same_process_alive']=False
    return result


if __name__=='__main__':
    result=dict(observed_at=datetime.now(timezone.utc).isoformat(),jobs=[inspect(path) for path in sys.argv[1:]])
    Path('jobs_status.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
