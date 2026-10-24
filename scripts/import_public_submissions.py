"""Archive visible submission scores and metrics while retaining observations."""

import hashlib
import json
from pathlib import Path
import re
import sys


root = Path(__file__).resolve().parents[1]
capture = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for record in capture["records"]:
    experiment = record["filename"].removesuffix(".ipynb")
    if not re.fullmatch(r"[A-Z][0-9]{3}", experiment):
        raise ValueError("Unexpected experiment identifier")
    match = re.search(r"/submissions/files/([a-f0-9-]{36})/", record["href"])
    if not match:
        raise ValueError("Unexpected submission link")
    target = root / f"experiments/{experiment}-public-submission.json"
    public = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    if public.get("submission_id", match[1]) != match[1]:
        raise ValueError("Use a new experiment record for a different submission")
    score = float(record["public_score_text"]) if record["public_score_text"] != "-" else None
    if not isinstance(record.get("private_candidate_selected"), bool):
        raise ValueError("Read the actual candidate checkbox state before importing")
    status = "scored" if score is not None and score >= 0 else "metrics_returned_score_pending" if record["metrics"] else "submitted"
    digest = hashlib.sha256((root / f"notebooks/candidates/{experiment}/factor.ipynb").read_bytes()).hexdigest()
    public.update(experiment=experiment, submission_id=match[1], observed_at=capture["observed_at"],
                  source="competition_submission_record_ui", source_url=capture["source_url"],
                  submitted_file=record["filename"], local_notebook_sha256=digest,
                  metrics_display_precision="rounded_by_platform_ui", displayed_public_score=score,
                  score_status=status, private_candidate_selected=record["private_candidate_selected"])
    if record["metrics"]:
        public["metrics"] = record["metrics"]
    public.setdefault("score_observations", []).append({"observed_at": capture["observed_at"], "displayed_score": score})
    target.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for manifest in (root / "submissions").glob(f"{experiment}-*/manifest.json"):
        frozen = json.loads(manifest.read_text(encoding="utf-8"))
        if frozen["notebook_sha256"] == digest:
            frozen.update(platform_submission_id=match[1], platform_run_status=status, platform_displayed_score=score)
            manifest.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": experiment, "status": status, "score": score}))
