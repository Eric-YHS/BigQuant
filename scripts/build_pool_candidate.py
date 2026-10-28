"""Build a candidate that keeps the frozen M060 kernel and appends the rank-pooled assembly.

The pooling function is copied verbatim from the submitted M063 notebook and only gains a
tree_weight parameter, so the difference against M063 is the single weight constant.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "submissions/M060-20261026-prepared/M060.ipynb"
SNIPPET = ROOT / ".local/m069_pool_snippet.py"


def code_sha(notebook: dict) -> str:
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    return hashlib.sha256(code.encode()).hexdigest()


def build(spec: dict) -> dict:
    candidate = spec["candidate"]
    tree_weight = float(spec["tree_weight"])
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    notebook = json.loads(PARENT.read_text(encoding="utf-8"))
    metadata = dict(notebook["metadata"])
    gifp = dict(metadata["gifp"])
    gifp.update(
        experiment=candidate,
        kind="pooled_opinion_assembly",
        parent_notebook_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        parent_experiment="M060",
        assembly_design={
            "aggregation": "cross-sectional percentile of each sealed head, mean of the middle four",
            "tree_weight": tree_weight,
            "base_weight": 1.0,
            "reference_sibling": "M063 (identical pooling at tree_weight 1.0)",
            "model_kernel": "unchanged from M060",
        },
    )
    metadata["gifp"] = gifp
    notebook["metadata"] = metadata
    snippet = SNIPPET.read_text(encoding="utf-8")
    cell = (f"# {candidate} assembly: {spec['note']}\n"
            f"TREE_WEIGHT = {tree_weight!r}\n\n{snippet}\n")
    notebook["cells"] = [
        {"cell_type": "markdown", "id": f"{candidate.lower()}-00", "metadata": {},
         "source": f"# {candidate} · {spec['title']}\n"},
        parent["cells"][1],
        {"cell_type": "code", "execution_count": None, "id": f"{candidate.lower()}-01",
         "metadata": {}, "outputs": [], "source": cell},
    ]
    dest = ROOT / "submissions" / spec["dest_dir"] / f"{candidate}.ipynb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(notebook, ensure_ascii=False, indent=1))
    return {
        "candidate": candidate,
        "file": str(dest.relative_to(ROOT)),
        "file_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "code_sha256": code_sha(notebook),
        "parent_code_sha256": code_sha(parent),
        "model_cell_unchanged": notebook["cells"][1] == parent["cells"][1],
    }


if __name__ == "__main__":
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(build(payload), ensure_ascii=False, indent=2))
