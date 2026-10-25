"""Run a fixed validation plan inside BigQuant with resumable, aggregate-only state."""

import contextlib
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from datetime import datetime, timezone


class Tee:
    def __init__(self, target, capture):
        self.target, self.capture = target, capture

    def write(self, value):
        self.target.write(value)
        self.capture.write(value)
        return len(value)

    def flush(self):
        self.target.flush()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_entry(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "competition_loader"}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = cell["source"]
            source = "".join(source) if isinstance(source, list) else source
            exec(compile(source, str(path), "exec"), namespace)
    return namespace, hashlib.sha256(path.read_bytes()).hexdigest()


def recoverable(error):
    name = type(error).__name__.lower()
    message = str(error).lower()
    if any(text in name + message for text in ("permission", "authentication", "invalid argument", "syntax error", "binder error", "not found")):
        return False
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    combined = name + " " + message
    if any(text in combined for text in ("timeout", "connection reset", "connection aborted", "connection closed", "temporarily unavailable", "service unavailable", "overloaded", "rate limit", "ratelimit", "interrupted stream", "chunkedencodingerror", "remotedisconnected")):
        return True
    return bool(re.search(r"\b(408|409|425|429|5\d\d)\b", combined)
                and any(text in combined for text in ("http", "status", "server error", "upstream")))


def run(plan_path="validation_plan.json"):
    import numpy as np
    import pandas as pd
    import psutil
    from bigmodule import M
    from threadpoolctl import threadpool_info, threadpool_limits

    plan_file = Path(plan_path)
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(plan_file.read_bytes()).hexdigest()
    state_path = Path(f"{plan['plan_id']}.state.json")
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["plan_sha256"] != fingerprint:
            raise ValueError("Validation plan changed; use a new plan id")
        previous = state.get("pid")
        if previous != os.getpid() and psutil.pid_exists(previous):
            process = psutil.Process(previous)
            if abs(process.create_time() - state.get("process_created", 0)) < 0.01:
                raise RuntimeError("The recorded validation process is still alive; observe that process")
    else:
        state = {"plan_id": plan["plan_id"], "plan_sha256": fingerprint, "started_at": stamp(), "completed": []}
    state.update(pid=os.getpid(), process_created=psutil.Process().create_time(), status="running")
    save(state_path, state)
    print("JOB_STARTED", json.dumps({"pid": state["pid"], "state": str(state_path), "plan_sha256": fingerprint}), flush=True)
    entries = {case["experiment"]: load_entry(Path(case["notebook"])) for case in plan["cases"]}
    # A single BLAS thread avoids oversubscribing many small cross-sectional regressions.
    with threadpool_limits(limits=plan["blas_threads"]):
        state["numeric_threads"] = [{"api": item["internal_api"], "threads": item["num_threads"]} for item in threadpool_info()]
        save(state_path, state)
        for case in plan["cases"]:
            namespace, notebook_hash = entries[case["experiment"]]
            previous = next((item for item in state["completed"] if item["case_id"] == case["case_id"]), None)
            if previous:
                if previous["notebook_sha256"] != notebook_hash:
                    raise ValueError("Completed case has a different Notebook hash")
                continue
            state.update(current_case=case["case_id"], phase="factor", updated_at=stamp())
            save(state_path, state)
            print("CASE_STARTED", json.dumps(case), flush=True)
            attempt = 0
            while True:
                attempt += 1
                try:
                    begin = time.perf_counter()
                    factor = namespace["main"]({"bar1m": "cpt_gifp_2026_stock_bar1m"}, case["start"], case["end"])
                    compute_seconds = time.perf_counter() - begin
                    counts = factor.groupby("date", observed=True).size()
                    state.update(phase="official_evaluation", updated_at=stamp())
                    save(state_path, state)
                    capture = io.StringIO()
                    evaluated = time.perf_counter()
                    with contextlib.redirect_stdout(Tee(sys.stdout, capture)), contextlib.redirect_stderr(Tee(sys.stderr, capture)):
                        output = M.gifp_eval.v1(factor_data=factor, show=False)
                    evaluation_seconds = time.perf_counter() - evaluated
                    output_fields = list(vars(output).keys()) if hasattr(output, "__dict__") else []
                    state["last_output_field_names"] = output_fields
                    save(state_path, state)
                    print("OUTPUT_FIELD_NAMES", json.dumps(output_fields), flush=True)
                    pairs = re.findall(r"(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)", capture.getvalue())
                    metrics = {key: float(value) for key, value in pairs}
                    exclusions = []
                    for dates, rows, sections in re.findall(r"dates=(\[[^\n]*?\])\s+rows=(\d+)\s+sections=(\d+)", capture.getvalue()):
                        exclusions.append({"dates": ast.literal_eval(dates), "rows": int(rows), "sections": int(sections)})
                    for key in ("ic_ir", "ic_mean", "max_drawdown", "sharpe_ratio", "turnover"):
                        try:
                            value = getattr(output, key, None)
                        except (KeyError, AttributeError):
                            value = None
                        if isinstance(value, (int, float, np.number)):
                            metrics[key] = float(value)
                    if len(metrics) != 5 or not all(np.isfinite(list(metrics.values()))):
                        raise ValueError("Could not capture all five finite official metrics")
                    if "expected_ic" in case and abs(metrics["ic_mean"] - case["expected_ic"]) > 1e-5:
                        raise ValueError("Independent Notebook reproduction changed IC by more than 1e-5")
                    record = dict(case, notebook_sha256=notebook_hash, completed_at=stamp(), metrics=metrics,
                                  rows=len(factor), sections=len(counts), min_rows_per_section=int(counts.min()),
                                  compute_seconds=compute_seconds, evaluation_seconds=evaluation_seconds,
                                  process_rss_mb=psutil.Process().memory_info().rss / 2**20,
                                  evaluation_exclusions=exclusions)
                    # The official output schema may expose aggregates for later report work.
                    record["output_field_names"] = output_fields
                    if 'cpu_model_audit' in factor.attrs:
                        fields = {'cutoff','training_rows','training_days','prediction_rows','trained',
                                  'latest_origin','latest_endpoint','feature_count'}
                        record['cpu_model_audit'] = [
                            {key: value for key, value in month.items() if key in fields}
                            for month in factor.attrs['cpu_model_audit']]
                    if 'slot_model_audit' in factor.attrs:
                        fields = {'cutoff','training_rows','training_days','prediction_rows','trained',
                                  'latest_origin','latest_endpoint','feature_count','trained_slots','slot_training_sections'}
                        record['slot_model_audit'] = [
                            {key:value for key,value in month.items() if key in fields}
                            for month in factor.attrs['slot_model_audit']]
                    if 'year_model_audit' in factor.attrs:
                        fields = {'cutoff','training_rows','training_days','prediction_rows','trained',
                                  'latest_origin','latest_endpoint','feature_count','trained_slots','slot_training_sections',
                                  'snapshot_cutoff','history_kind'}
                        record['year_model_audit'] = [
                            {key:value for key,value in month.items() if key in fields}
                            for month in factor.attrs['year_model_audit']]
                    state["completed"].append(record)
                    state.update(updated_at=stamp(), phase="case_complete")
                    save(state_path, state)
                    print("CASE_COMPLETED", json.dumps(record), flush=True)
                    del factor, output
                    break
                except Exception as error:
                    if not recoverable(error):
                        state.update(status="failed", error_type=type(error).__name__, error=str(error), updated_at=stamp())
                        save(state_path, state)
                        raise
                    delay = min(30, 2 ** min(attempt, 5))
                    state.update(phase="transient_retry", retry=attempt, retry_seconds=delay, error_type=type(error).__name__, updated_at=stamp())
                    save(state_path, state)
                    print("RECOVERABLE_RETRY", json.dumps({"attempt": attempt, "seconds": delay, "type": type(error).__name__}), flush=True)
                    time.sleep(delay)
    state.update(status="complete", current_case=None, phase="complete", updated_at=stamp())
    save(state_path, state)
    print("JOB_COMPLETE", json.dumps({"completed_cases": len(state["completed"])}), flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "validation_plan.json")
