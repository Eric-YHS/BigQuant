"""Keep public experiment aggregates separate from runtime monitoring fields."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime


def check_cpu_months(case):
    months = case.get('cpu_model_audit')
    if months is None:
        return
    if not months or sum(month['prediction_rows'] for month in months) != case['rows']:
        raise ValueError('Monthly prediction counts do not match the evaluated output')
    seen = set()
    first_month = datetime.fromisoformat(case['start']).replace(day=1,hour=0,minute=0,second=0,microsecond=0)
    last_month = datetime.fromisoformat(case['end']).replace(day=1,hour=0,minute=0,second=0,microsecond=0)
    for month in months:
        cutoff = datetime.fromisoformat(month['cutoff'])
        if cutoff != cutoff.replace(day=1,hour=0,minute=0,second=0,microsecond=0) or cutoff in seen:
            raise ValueError('Invalid or duplicate monthly fitting cutoff')
        if not first_month<=cutoff<=last_month or month['prediction_rows']<=0:
            raise ValueError('Fitting and prediction months do not match the evaluated interval')
        seen.add(cutoff)
        if month['training_rows']<0 or not 0<=month['training_days']<=126:
            raise ValueError('Invalid training sample counts')
        if month['trained']:
            if month['training_rows']<50000 or month['training_days']<20 or month['feature_count']!=10:
                raise ValueError('A fitted month lacks the fixed sample requirements')
            origin = datetime.fromisoformat(month['latest_origin'])
            endpoint = datetime.fromisoformat(month['latest_endpoint'])
            if not origin<endpoint<cutoff:
                raise ValueError('A training endpoint is not fully mature before the fit')
        elif month['training_rows']>=50000 and month['training_days']>=20:
            raise ValueError('An eligible month unexpectedly skipped training')


def check_slot_months(case,allow_pressure_only=False):
    months = case.get('slot_model_audit')
    if months is None:
        return 0
    model_rows=sum(month['prediction_rows'] for month in months)
    if not months or model_rows>case['rows'] or (not allow_pressure_only and model_rows!=case['rows']):
        raise ValueError('Slot-model monthly counts differ from output')
    seen=set()
    for month in months:
        cutoff=datetime.fromisoformat(month['cutoff'])
        if cutoff!=cutoff.replace(day=1,hour=0,minute=0,second=0,microsecond=0) or cutoff in seen:
            raise ValueError('Invalid slot-model cutoff')
        seen.add(cutoff)
        first=datetime.fromisoformat(case['start']).replace(day=1,hour=0,minute=0,second=0,microsecond=0)
        last=datetime.fromisoformat(case['end']).replace(day=1,hour=0,minute=0,second=0,microsecond=0)
        if not first<=cutoff<=last or month['prediction_rows']<=0 or not 0<=month['training_days']<=126:
            raise ValueError('Invalid slot-model time or counts')
        sections=month['slot_training_sections']
        if len(sections)!=16 or any(not isinstance(n,int) or n<0 or n>126 for n in sections):
            raise ValueError('Invalid per-slot training counts')
        trained=[i for i,n in enumerate(sections) if n>=20]
        if month['trained_slots']!=trained or month['trained']!=bool(trained) or month['feature_count']!=48:
            raise ValueError('Slot-model fit differs from registered minimums')
        if month['training_rows']:
            origin=datetime.fromisoformat(month['latest_origin'])
            endpoint=datetime.fromisoformat(month['latest_endpoint'])
            if not origin<endpoint<cutoff:
                raise ValueError('Immature slot-model training label')
    return case['rows']-model_rows


def import_state(path):
    root = Path(__file__).resolve().parents[1]
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    plans = [path for path in (root / "configs").glob("*.json") if json.loads(path.read_text(encoding="utf-8")).get("plan_id") == state["plan_id"]]
    if len(plans) != 1:
        raise ValueError("Expected one matching local validation plan")
    plan_path = plans[0]
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != state["plan_sha256"]:
        raise ValueError("Downloaded state does not match the local plan")
    public = {key: state[key] for key in ("plan_id", "plan_sha256", "status", "numeric_threads", "completed")}
    if state["status"] == "failed":
        error = state.get("error", "")
        public["failure"] = {"case_id": state.get("current_case"), "type": state.get("error_type"),
                             "message": error.splitlines()[0] if error else ""}
        if error.startswith("Missing rate exceeds"):
            public["failure"]["coverage_excerpt"] = error
    for item in public["completed"]:
        check_cpu_months(item)
        notebook = root / "notebooks/candidates" / item["experiment"] / "factor.ipynb"
        if hashlib.sha256(notebook.read_bytes()).hexdigest() != item["notebook_sha256"]:
            raise ValueError(f"Notebook hash mismatch for {item['case_id']}")
        metadata=json.loads(notebook.read_text(encoding='utf-8'))['metadata']['gifp']
        blend=metadata.get('kind')=='causal_slot_model' and 0<metadata.get('pressure_weight',0)<1
        extra=check_slot_months(item,allow_pressure_only=blend)
        if 'year_model_audit' in item:
            extra=check_year_months(item)
        if extra:
            item['pressure_only_output_rows']=extra
        item.pop("output_field_names", None)
    folder = root / "experiments" / state["plan_id"]
    folder.mkdir(exist_ok=True)
    (folder / "results.json").write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ["case_id", "experiment", "role", "start", "end", "ic_mean", "ic_ir", "sharpe_ratio", "turnover", "max_drawdown", "rows", "sections", "compute_seconds", "evaluation_seconds", "process_rss_mb", "notebook_sha256"]
    with (folder / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in public["completed"]:
            record = {key: item[key] for key in fields if key in item}
            record.update(item["metrics"])
            writer.writerow(record)
    print(json.dumps({"plan": state["plan_id"], "status": state["status"], "cases": len(public["completed"])}))


def check_year_months(case):
    months=case['year_model_audit']
    if not months or sum(month['prediction_rows'] for month in months)>case['rows']:
        raise ValueError('Year-model prediction counts differ')
    seen=set()
    for month in months:
        cutoff=datetime.fromisoformat(month['cutoff'])
        first=datetime.fromisoformat(case['start']).replace(day=1,hour=0,minute=0,second=0,microsecond=0)
        last=datetime.fromisoformat(case['end']).replace(day=1,hour=0,minute=0,second=0,microsecond=0)
        if cutoff!=cutoff.replace(day=1,hour=0,minute=0,second=0,microsecond=0) or cutoff in seen or not first<=cutoff<=last:
            raise ValueError('Invalid year-model prediction month')
        seen.add(cutoff)
        if month['history_kind']=='rolling':
            shadow=dict(case,rows=month['prediction_rows'],slot_model_audit=[month])
            check_slot_months(shadow)
        elif month['history_kind']=='year_prefix':
            boundary=datetime.fromisoformat(month['snapshot_cutoff'])
            origin=datetime.fromisoformat(month['latest_origin'])
            endpoint=datetime.fromisoformat(month['latest_endpoint'])
            if not origin<endpoint<boundary<=cutoff or boundary.month!=1 or boundary.day!=1:
                raise ValueError('A prefix model uses future information')
            if month['feature_count']!=48 or not month['trained'] or month['trained_slots']!=list(range(16)):
                raise ValueError('Incomplete prefix fitting evidence')
            if len(month['slot_training_sections'])!=16 or min(month['slot_training_sections'])<20:
                raise ValueError('Prefix model has too few fitted sections')
        else:
            raise ValueError('Unknown year-model history policy')
    return case['rows']-sum(month['prediction_rows'] for month in months)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("state")
    import_state(parser.parse_args().state)
