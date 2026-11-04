"""Static look-ahead audit for prepared competition notebooks.

No market data, no network, no notebook execution: this reads the source cells of every
prepared candidate and flags constructs that can make a factor depend on information that
was not available at its own timestamp. Run it before every submission.

Usage:
    python scripts/audit_causality.py                 # all prepared notebooks
    python scripts/audit_causality.py path/to/x.ipynb # one notebook
    python scripts/audit_causality.py --json out.json # optional report path
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (rule id, regex, severity, what it means)
RULES = [
    ("BACKWARD_EXPOSURE_SHIFT",
     r"days\[\s*i\s*-\s*[A-Za-z_]+\s*\]",
     "blocking",
     "An exposure snapshot is attached to an EARLIER trading day, so section D uses the "
     "snapshot produced on D+k. A causal lag must map d -> d+k, never d -> d-k."),
    ("FUTURE_QUERY_HI",
     r"hi\s*=\s*_pdt\.Timestamp\(end_date\)\s*\+",
     "blocking",
     "The auxiliary-data query upper bound extends past the requested evaluation window."),
    ("NEGATIVE_SHIFT",
     r"\.shift\(\s*-",
     "blocking",
     "Negative shift pulls values from the future."),
    ("SQL_LEAD",
     r"\blead\s*\(",
     "blocking",
     "SQL lead() reads a later row."),
    ("WHOLE_WINDOW_LABEL_QUERY",
     r"filters\s*=\s*\{['\"]date['\"]\s*:\s*\[[^\]]*str\(hi\)",
     "info",
     "An auxiliary query spans the whole prediction window. Informational only: check that "
     "no value from a later section is actually consumed."),
    ("NEXT_DAY_LABEL_IN_USE",
     r"return_rate",
     "info",
     "return_rate is the NEXT-day same-clock return. Any training use needs an explicit "
     "label-realisation buffer before the first predicted section."),
    ("END_DATE_PLUS_DAYS",
     r"Timestamp\(end_date\)\s*\+\s*[A-Za-z_]*Timedelta",
     "blocking",
     "Any query/feature upper bound that advances past end_date reads rows from the future."),
    ("BACKWARD_DAY_INDEX",
     r"days\[\s*i\s*-\s*\d+\s*\]",
     "blocking",
     "A day index is decremented to attach a later snapshot to an earlier section."),
]

# Conditional check: a model fitted inside the submission notebook must declare an explicit
# label-realisation buffer, otherwise its training rows can overlap the prediction period.
FIT_GUARD_MARKERS = r"LABEL_BUFFER_DAYS|label_realised|realised_on"

# Protections that must be present in the frozen model body.
SAFEGUARDS = [
    ("CUTOFF_LABEL_BOUND", r"endpoint_date\.lt\(cutoff\)", "training labels end before the fit cut-off"),
    ("SNAPSHOT_BOUND", r"latest_endpoint.*boundary.*cutoff|latest_origin.*latest_endpoint", "frozen model snapshot boundary"),
    ("CAUSAL_FEATURE_END", r"feature_end", "1130/1500 windows anchored to the last legal minute"),
]

BLOCKING = {r[0] for r in RULES if r[2] == "blocking"}


def code_of(nb: dict) -> str:
    return "\n".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"
    )


def strip_comments(src: str) -> str:
    """Remove Python comments so documentation of a bug never looks like the bug itself.

    Comments describing a removed look-ahead pattern (e.g. "the old d -> days[i-2]
    mapping") must not be counted as live code. Falls back to the raw source if the
    concatenated cells are not tokenisable.
    """
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return src
    lines = src.splitlines(keepends=True)
    for t in toks:
        if t.type != tokenize.COMMENT:
            continue
        row, col = t.start
        if row - 1 >= len(lines):
            continue
        line = lines[row - 1]
        end = min(col + len(t.string), len(line))
        # Blank the comment characters in place; keeping offsets/line breaks intact means
        # every regex still sees the exact original code layout.
        lines[row - 1] = line[:col] + " " * (end - col) + line[end:]
    return "".join(lines)


def audit(path: Path) -> dict:
    # Relative CLI paths (e.g. submissions/W060-.../W060.ipynb) are not children of ROOT
    # until resolved; resolve both sides before calling relative_to().
    path = path.resolve()
    root = ROOT.resolve()
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = strip_comments(code_of(nb))
    hits = []
    for rid, pattern, severity, meaning in RULES:
        found = re.findall(pattern, code)
        if found:
            hits.append({"rule": rid, "severity": severity, "count": len(found),
                         "meaning": meaning})
    if re.search(r"model\.fit\(", code) and not re.search(FIT_GUARD_MARKERS, code):
        hits.append({"rule": "UNGUARDED_IN_NOTEBOOK_FIT", "severity": "blocking", "count": 1,
                     "meaning": "A model is fitted inside the submission run without an "
                                "explicit label-realisation buffer; next-day labels near the "
                                "cut-off leak the first prediction day."})

    # Positive causal contract: deleting the offending line is NOT enough. Any notebook that
    # consumes the exposure table must prove the forward (d -> d+k) direction, and any notebook
    # that queries return_rate for a feature must prove a positive lag before use.
    if "_head_exposure" in code and not re.search(r"days\[\s*i\s*\+\s*RISK_LAG\s*\]", code):
        hits.append({"rule": "EXPOSURE_DIRECTION_NOT_CAUSAL", "severity": "blocking", "count": 1,
                     "meaning": "Exposure is consumed but no forward d -> d+RISK_LAG mapping "
                                "exists; section D must only see the snapshot of D-2."})
    if "_tilt_vol" in code and "return_rate" in code:
        # return_rate[D] is the D -> D+1 forward return, realised at D+1 15:00. A positive
        # shift of >= 1 trading day before merging it onto section D is mandatory.
        if not re.search(r"\.shift\(\s*(?!-)", code):
            hits.append({"rule": "FORWARD_LABEL_NO_LAG", "severity": "blocking", "count": 1,
                         "meaning": "return_rate is a next-day forward label; without a positive "
                                    "shift the feature at section D contains D+1 information."})
    guards = []
    for gid, pattern, meaning in SAFEGUARDS:
        guards.append({"guard": gid, "present": bool(re.search(pattern, code)),
                       "meaning": meaning})
    blocking = [h["rule"] for h in hits if h["severity"] == "blocking"]
    try:
        rel = str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        rel = str(path).replace("\\", "/")
    return {"file": rel,
            "candidate": path.stem, "cells": len(nb["cells"]),
            "verdict": "FAIL" if blocking else "PASS",
            "blocking": blocking, "hits": hits, "safeguards": guards}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--json", dest="report", default="")
    args = ap.parse_args()

    if args.paths:
        files = [Path(p) for p in args.paths]
    else:
        files = sorted(ROOT.glob("submissions/*/*.ipynb"))
    rows = [audit(p) for p in files if p.exists()]
    fails = [r for r in rows if r["verdict"] == "FAIL"]
    print("audited %d notebooks | FAIL %d | PASS %d"
          % (len(rows), len(fails), sum(r["verdict"] == "PASS" for r in rows)))
    for r in rows:
        if r["verdict"] != "PASS":
            print("%-6s %-16s %s" % (r["verdict"], r["candidate"],
                                     ",".join(r["blocking"])))
        elif r["candidate"] in ("W060", "W061"):
            print("%-6s %-16s (clean)" % (r["verdict"], r["candidate"]))
    if args.report:
        Path(args.report).write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
        print("report", args.report)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
