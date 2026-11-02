"""Append a coarse-quantisation cell to a prepared candidate and re-seal the hashes.

Usage:
    python scripts/add_quant.py --dir submissions/W052-20261104-prepared --bins 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELL = '''# --- coarse quantisation of the finished factor (appended cell) ---
import numpy as _npq

QUANT_BINS = {bins}

_quant_inner_main = main

def main(datasources, start_date, end_date):
    out = _quant_inner_main(datasources, start_date, end_date)
    k = int(QUANT_BINS)
    if k > 1 and len(out):
        g = out.groupby('date')['factor']
        n = g.transform('count').to_numpy(dtype=float)
        r = (g.rank(method='first').to_numpy(dtype=float) - 1.0) / _npq.maximum(n, 1.0)
        b = _npq.minimum((r * k).astype(int), k - 1)
        out = out.copy()
        out['factor'] = (b - (k - 1) / 2.0) / max((k - 1) / 2.0, 1e-9)
        print('QUANT_BINS k=%d rows=%d uniq=%d' % (k, len(out), out['factor'].nunique()))
    return out
'''


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def notebook_code(nb: dict) -> str:
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    return "\n".join(cells)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--bins", type=int, required=True)
    args = ap.parse_args()

    root = Path(args.dir)
    ipynb = next(root.glob("*.ipynb"))
    nb = json.loads(ipynb.read_text(encoding="utf-8"))
    cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": CELL.format(bins=args.bins).splitlines(keepends=True),
    }
    nb["cells"].append(cell)

    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    ipynb.write_text(text, encoding="utf-8")
    raw = ipynb.read_bytes()
    build_path = root / "build.json"
    build = json.loads(build_path.read_text(encoding="utf-8")) if build_path.exists() else {}
    build.update({
        "cells": sum(1 for c in nb["cells"] if c.get("cell_type") == "code"),
        "file_bytes": len(raw),
        "file_sha256": digest(raw),
        "code_sha256": digest(notebook_code(nb).encode("utf-8")),
        "overrides": {**build.get("overrides", {}), "QUANT_BINS": str(args.bins)},
    })
    build_path.write_text(json.dumps(build, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"file_sha256": build["file_sha256"], "code_sha256": build["code_sha256"],
                      "file_bytes": build["file_bytes"], "cells": build["cells"],
                      "bins": args.bins}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
