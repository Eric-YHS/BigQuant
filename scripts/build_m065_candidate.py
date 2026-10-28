"""Build the M065 prepared notebook from the frozen M060 parent.

M065 keeps the complete M060 model kernel and changes only the assembly:
  base_weight 1.0 -> 0.5  (the mature linear reference no longer dominates the
                           four annual rank-tree heads that produced M060's
                           official IC, ICIR and Sharpe improvement)
  memory      0.0 -> 0.15 (one-section persistence on the 15-minute grid, which
                           uses only the immediately preceding available section)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "submissions/M060-20261026-prepared/M060.ipynb"
DEST = ROOT / "submissions/M065-20261027-prepared/M065.ipynb"

CELL = '''# M065 assembly: rebalance the mature linear reference and add one-section persistence.
M065_SPEC = dict(BLEND_SPEC, base_weight=0.5, memory=0.15)

def main(datasources,start_date,end_date):
    return blend_main(_base_main,tree_components_main,datasources,start_date,end_date,M065_SPEC)
'''


def code_sha(notebook: dict) -> str:
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    return hashlib.sha256(code.encode()).hexdigest()


def main() -> int:
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    notebook = json.loads(PARENT.read_text(encoding="utf-8"))
    metadata = dict(notebook["metadata"])
    gifp = dict(metadata["gifp"])
    gifp.update(
        experiment="M065",
        kind="annual_symmetric_lambdarank_rebalanced_persistence",
        parent_notebook_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        parent_experiment="M060",
        assembly_design={
            "base_weight": 0.5,
            "tree_weight": 1.0,
            "component_weights": gifp["blend_spec"]["component_weights"]
            if "blend_spec" in gifp
            else {"lin": 0.5, "gb": 1.0, "clf5": 1.0, "clf12": 1.0, "clf25": 1.0, "book": 0.5},
            "memory": 0.15,
            "memory_scope": "previous available section with an exact 15-minute gap on the same trading day",
        },
    )
    metadata["gifp"] = gifp
    notebook["metadata"] = metadata
    notebook["cells"] = [
        {
            "cell_type": "markdown",
            "id": "m065-00",
            "metadata": {},
            "source": "# M065 · M060 模型核 + 重平衡与一段持续的组合\n",
        },
        parent["cells"][1],
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "m065-01",
            "metadata": {},
            "outputs": [],
            "source": CELL,
        },
    ]
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(
        {
            "file": str(DEST),
            "file_sha256": hashlib.sha256(DEST.read_bytes()).hexdigest(),
            "code_sha256": code_sha(notebook),
            "parent_code_sha256": code_sha(parent),
            "cells": len(notebook["cells"]),
        }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
