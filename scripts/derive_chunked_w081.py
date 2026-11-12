"""Derive a memory-bounded, strictly-causal W080 chunking ablation.

The factor parameters and model weights remain identical to W080.  Only the
internal base/tree evaluation block size changes from six months to two
months, with the same causal lookback on each block.  This is intended to
reduce peak memory on the free runtime; it is not an official submission.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--parent",
        default="submissions/W080-20261113-prepared/W080.ipynb",
    )
    ap.add_argument(
        "--output",
        default="submissions/W081-20261113-prepared/W081.ipynb",
    )
    args = ap.parse_args()
    parent = Path(args.parent)
    nb = copy.deepcopy(json.loads(parent.read_text(encoding="utf-8")))
    replacements = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "pd.DateOffset(months=6)" not in source:
            continue
        source = source.replace("pd.DateOffset(months=6)", "pd.DateOffset(months=2)")
        source = source.replace(
            "# evaluate in half-year chunks: identical values (each chunk re-reads its own look-back), bounded memory",
            "# evaluate in two-month chunks: identical causal lookback, lower peak memory",
        )
        cell["source"] = source.splitlines(keepends=True)
        replacements += 1
    if replacements != 1:
        raise RuntimeError(f"expected one cell containing two six-month loops, changed {replacements}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "candidate": "W081",
                "parent": str(parent),
                "output": str(out),
                "changed_loops": replacements,
                "file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
