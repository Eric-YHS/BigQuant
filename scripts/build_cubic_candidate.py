"""Build M075: the frozen M060 kernel, percentile trimmed consensus at t=2.0, then a cubic tail stretch."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "submissions/M060-20261026-prepared/M060.ipynb"
SNIPPET = ROOT / ".local/m075_cubic_snippet.py"


def code_sha(notebook: dict) -> str:
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    return hashlib.sha256(code.encode()).hexdigest()


def build(spec: dict) -> dict:
    candidate = spec["candidate"]
    tree_weight = float(spec["tree_weight"])
    tail_cubic = float(spec["tail_cubic"])
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    notebook = json.loads(PARENT.read_text(encoding="utf-8"))
    metadata = dict(notebook["metadata"])
    gifp = dict(metadata["gifp"])
    gifp.update(
        experiment=candidate,
        kind="pooled_opinion_assembly_with_tail_stretch",
        parent_notebook_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        parent_experiment="M060",
        assembly_design={
            "aggregation": "cross-sectional percentile of each sealed head, mean of the middle four",
            "tree_weight": tree_weight,
            "base_weight": 1.0,
            "tail_stretch": f"z <- z + {tail_cubic} * z**3, re-standardized with the same two-pass clip",
            "reference_sibling": "M070 (identical pooling at tree_weight 2.0, no tail stretch)",
            "model_kernel": "unchanged from M060",
        },
    )
    metadata["gifp"] = gifp
    notebook["metadata"] = metadata
    snippet = SNIPPET.read_text(encoding="utf-8")
    cell = (f"# {candidate} assembly: percentile trimmed consensus at tree weight {tree_weight:g}, "
            f"then cubic tail stretch {tail_cubic:g}\n"
            f"TREE_WEIGHT = {tree_weight!r}\n"
            f"TAIL_CUBIC = {tail_cubic!r}\n\n{snippet}\n")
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
    kernel_parent = hashlib.sha256("".join(parent["cells"][1]["source"]).encode()).hexdigest()
    kernel_new = hashlib.sha256("".join(notebook["cells"][1]["source"]).encode()).hexdigest()
    return {
        "candidate": candidate,
        "dest": str(dest.relative_to(ROOT)),
        "bytes": dest.stat().st_size,
        "file_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "code_sha256": code_sha(notebook),
        "parent_code_sha256": code_sha(parent),
        "kernel_sha256": kernel_new,
        "model_cell_unchanged": kernel_parent == kernel_new,
        "crlf": dest.read_bytes().count(b"\r\n"),
    }


if __name__ == "__main__":
    result = build(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(json.dumps(result, indent=1))
