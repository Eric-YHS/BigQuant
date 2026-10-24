"""Compare the platform's downloaded Notebook with the evaluated local artifact."""

import argparse
import hashlib
import json
from pathlib import Path
import re


parser = argparse.ArgumentParser()
parser.add_argument("experiment")
parser.add_argument("download")
args = parser.parse_args()
if not re.fullmatch(r"[A-Z][0-9]{3}", args.experiment):
    raise ValueError("Invalid experiment identifier")
root = Path(__file__).resolve().parents[1]
original = root / f"notebooks/candidates/{args.experiment}/factor.ipynb"
download = Path(args.download)
local_nb = json.loads(original.read_text(encoding="utf-8"))
server_nb = json.loads(download.read_text(encoding="utf-8"))
if local_nb != server_nb:
    raise ValueError("Downloaded Notebook JSON differs from the evaluated artifact; review the differences")
local_digest = hashlib.sha256(original.read_bytes()).hexdigest()
download_digest = hashlib.sha256(download.read_bytes()).hexdigest()
record_path = root / f"experiments/{args.experiment}-public-submission.json"
record = json.loads(record_path.read_text(encoding="utf-8"))
if record["local_notebook_sha256"] != local_digest:
    raise ValueError("Public submission record refers to a different local Notebook")
record.update(downloaded_notebook_sha256=download_digest, notebook_json_equal=True, entry_source_equal=True)
record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
for manifest in (root / "submissions").glob(f"{args.experiment}-*/manifest.json"):
    value = json.loads(manifest.read_text(encoding="utf-8"))
    if value["notebook_sha256"] == local_digest:
        value.update(downloaded_notebook_sha256=download_digest, downloaded_notebook_json_equal=True)
        manifest.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"experiment": args.experiment, "notebook_json_equal": True, "download_sha256": download_digest}))
