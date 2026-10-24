"""Verify code fingerprints and archive platform aggregate diagnostics."""

import hashlib
import json
from pathlib import Path
import sys


root = Path(__file__).resolve().parents[1]
result = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if result.get("status") != "complete" or len(result["years"]) != 5:
    raise ValueError("Expected five completed annual diagnostics")
for experiment, digest in result["notebook_sha256"].items():
    if hashlib.sha256((root / f"notebooks/candidates/{experiment}/factor.ipynb").read_bytes()).hexdigest() != digest:
        raise ValueError("Notebook fingerprint mismatch")
if hashlib.sha256((root / "scripts/run_platform_diagnostics.py").read_bytes()).hexdigest() != result["script_sha256"]:
    raise ValueError("Diagnostic script fingerprint mismatch")
target = root / "experiments/pressure45safe-20261023-d/candidate_diagnostics.json"
target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(target)
