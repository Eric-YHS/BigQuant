"""Inspect the exact recorded job process and public evaluation docstring."""

import json
from pathlib import Path
import sys

import psutil


state = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
result = {key: state.get(key) for key in ("plan_id", "status", "pid", "process_created", "current_case", "phase", "updated_at")}
result["completed_cases"] = len(state.get("completed", state.get("years", [])))
try:
    process = psutil.Process(state["pid"])
    same = abs(process.create_time() - state["process_created"]) < .01
    result["same_process_alive"] = same and process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    if same:
        result.update(process_status=process.status(), rss_mb=process.memory_info().rss / 2**20,
                      cpu_seconds=sum(process.cpu_times()[:2]))
except psutil.NoSuchProcess:
    result["same_process_alive"] = False
print(json.dumps(result, ensure_ascii=False, indent=2))
Path("job_status.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
if "--eval-doc" in sys.argv:
    from bigmodule import M
    doc = getattr(M.gifp_eval.v1, "__doc__", None)
    Path("evaluation_docstring.txt").write_text(str(doc or "The evaluation callable has no public docstring.") + "\n", encoding="utf-8")
