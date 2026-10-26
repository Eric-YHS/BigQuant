"""Screen registered model combination algorithms using authorized scored components."""

import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

from run_full135_research import parse_metrics, sha
from run_platform_validation import Tee, recoverable, save, stamp
from consensus_blend import consensus_blend


def run(plan_path):
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_limits
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_bytes())
    for name, digest in plan['sources'].items():
        if sha(name) != digest: raise ValueError('Screen source changed: ' + name)
    for item in (plan['base'], plan['components']):
        if sha(item['file']) != item['sha256']: raise ValueError('Scored component bytes changed')
    state_path = Path(plan['plan_id'] + '.state.json')
    if state_path.exists(): raise ValueError('Allocate a new screen or inspect its existing state')
    state = dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), status='running', pid=os.getpid(),
                 process_created=psutil.Process().create_time(), started_at=stamp(), completed=[])
    save(state_path, state)
    try:
        with threadpool_limits(limits=1):
            base = pd.read_parquet(plan['base']['file'])
            components = pd.read_parquet(plan['components']['file'])
            for item in plan['cases']:
                state.update(current_case=item['id'], phase='official_evaluation'); save(state_path, state)
                frame = consensus_blend(base, components, item['spec'])
                if len(frame) != len(base): raise ValueError('Combination changed the official grid')
                attempts = 0
                while True:
                    try:
                        capture = io.StringIO()
                        began = time.perf_counter()
                        with contextlib.redirect_stdout(Tee(sys.stdout, capture)), contextlib.redirect_stderr(Tee(sys.stderr, capture)):
                            output = M.gifp_eval.v1(factor_data=frame, show=False)
                        metrics = parse_metrics(capture.getvalue()); del output
                        break
                    except Exception as error:
                        if not recoverable(error): raise
                        attempts += 1; time.sleep(min(30, 2 ** min(attempts, 5)))
                state['completed'].append(dict(case_id=item['id'], spec=item['spec'], metrics=metrics,
                    rows=len(frame), sections=int(frame.date.nunique()), evaluation_seconds=time.perf_counter()-began, completed_at=stamp()))
                save(state_path, state); del frame; gc.collect()
            state.update(status='complete', phase='complete', completed_at=stamp())
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error)); raise
    finally: save(state_path, state)


if __name__ == '__main__': run(sys.argv[1])
