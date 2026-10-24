"""Verify diagnostic code versions and preserve annual aggregate inference."""

import hashlib
import json
from pathlib import Path
import sys


root = Path(__file__).resolve().parents[1]
result = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if result["status"] != "complete" or len(result["years"]) != 10:
    raise ValueError("Expected ten completed annual diagnostic cases")
for name, digest in result["notebook_sha256"].items():
    if hashlib.sha256((root / f"notebooks/candidates/{name}/factor.ipynb").read_bytes()).hexdigest() != digest:
        raise ValueError("Notebook fingerprint mismatch")
for path, key in (("scripts/run_rank_ic_diagnostics.py", "script_sha256"), ("src/gifp_factor/statistics.py", "statistics_sha256")):
    if hashlib.sha256((root / path).read_bytes()).hexdigest() != result[key]:
        raise ValueError("Diagnostic implementation fingerprint mismatch")
keys = ("plan_id", "status", "scope", "label_usage", "settings", "notebook_sha256", "script_sha256", "statistics_sha256", "years")
public = {key: result[key] for key in keys}
folder = root / "experiments" / result["plan_id"]
folder.mkdir(exist_ok=True)
(folder / "results.json").write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(folder)
