"""Set assembly parameters on a prepared candidate and re-seal the hashes.

Usage:
    python scripts/set_params.py --dir submissions/W047-20261103-prepared \
        --set TILT_K=-1.5 --set TRIM_MIDDLE=0.35 --set EWMA_ALPHA=0.7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

PARAM_RE = r"^%s\s*=\s*[^\n#]+"


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def notebook_code(nb: dict) -> str:
    # Must match the submission guard (task_submit.py VERIFY_JS) and add_quant.py:
    # code cells joined with a newline. Joining with '' silently produced build.json
    # hashes that no submission guard could ever match (W050, 2026-11-04).
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    return "\n".join(cells)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    root = Path(args.dir)
    ipynb = next(root.glob("*.ipynb"))
    nb = json.loads(ipynb.read_text(encoding="utf-8"))
    sets = dict(item.split("=", 1) for item in args.set)
    touched = {}
    for name, value in sets.items():
        pattern = re.compile(PARAM_RE % re.escape(name), re.M)
        hit = 0
        for cell in nb["cells"]:
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell["source"])
            new, n = pattern.subn("%s = %s" % (name, value), src)
            if n:
                cell["source"] = new.splitlines(keepends=True)
                hit += n
        touched[name] = hit
        if not hit:
            raise SystemExit("parameter not found: %s" % name)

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
        "overrides": {**build.get("overrides", {}), **sets},
        "override_hits": touched,
    })
    build_path.write_text(json.dumps(build, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"file_sha256": build["file_sha256"], "code_sha256": build["code_sha256"],
                      "file_bytes": build["file_bytes"], "overrides": sets}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
