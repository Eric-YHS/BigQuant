"""Run independent fixed plans sequentially, retaining failed ablation evidence."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil
from run_platform_validation import save, stamp


plans = [Path(value) for value in sys.argv[1:]]
if not plans:
    raise ValueError("Provide fixed plan files")
digest = hashlib.sha256(b"".join(path.read_bytes() for path in plans)).hexdigest()
path = Path(f"research-batch-{digest[:12]}.state.json")
state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"completed": []}
previous_pid = state.get("pid")
if previous_pid and psutil.pid_exists(previous_pid):
    previous = psutil.Process(previous_pid)
    if previous.is_running() and abs(previous.create_time() - state.get("process_created", 0)) < .01:
        raise RuntimeError("The recorded batch process is alive; observe it")
state.update(plan_id=f"research-batch-{digest[:12]}", status="running", pid=os.getpid(),
             process_created=psutil.Process().create_time(), plans_sha256=digest, updated_at=stamp())
save(path, state)
for plan_file in plans:
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    if any(item["plan_id"] == plan["plan_id"] for item in state["completed"]):
        continue
    state.update(current_case=plan["plan_id"], updated_at=stamp())
    save(path, state)
    with Path(f"{plan['plan_id']}.log").open("a", encoding="utf-8") as log:
        child = subprocess.run([sys.executable, "-u", "run_platform_validation.py", str(plan_file)],
                               stdout=log, stderr=subprocess.STDOUT)
    result_file = Path(f"{plan['plan_id']}.state.json")
    result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
    state["completed"].append({"plan_id": plan["plan_id"], "exit_code": child.returncode,
                               "status": result.get("status", "missing_state"),
                               "completed_cases": len(result.get("completed", []))})
    state.update(updated_at=stamp())
    save(path, state)
    print("PLAN_FINISHED", json.dumps(state["completed"][-1]), flush=True)
state.update(status="complete" if all(item["status"] == "complete" for item in state["completed"]) else "complete_with_failures",
             current_case=None, updated_at=stamp())
save(path, state)
