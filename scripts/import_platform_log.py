"""Import completed experiment summaries from an aggregate BigQuant run log."""

import argparse
import csv
import json
import re
from pathlib import Path


def import_log(path):
    root = Path(__file__).resolve().parents[1]
    log = Path(path).read_text(encoding="utf-8-sig").replace("\u00a0", " ")
    current, completed, dependencies = None, [], {}
    for line in log.splitlines():
        if line.startswith("DEPENDENCIES "):
            dependencies = json.loads(line.partition(" ")[2])
        elif line.startswith("EXPERIMENT_START "):
            current = json.loads(line.partition(" ")[2])
            current["dependencies"] = dependencies.copy()
        elif current is not None and line.startswith("FACTOR_SUMMARY "):
            current["factor_summary"] = json.loads(line.partition(" ")[2])
        elif current is not None and "gifp_eval._latest version=" in line:
            current["evaluation_version"] = re.search(r"version='([^']+)'", line).group(1)
        elif current is not None and "ic_mean=" in line:
            pairs = re.findall(r"(ic_ir|ic_mean|max_drawdown|sharpe_ratio|turnover)=([-+0-9.eE]+)", line)
            current["metrics"] = {key: float(value) for key, value in pairs}
        elif current is not None and line.startswith("EXPERIMENT_END "):
            end = json.loads(line.partition(" ")[2])
            if end["id"] != current["id"] or len(current.get("metrics", {})) != 5:
                raise ValueError("Incomplete or mismatched experiment metrics")
            current["evaluation_seconds"] = end["eval_seconds"]
            completed.append(current)
            current = None
    if not completed:
        raise ValueError("No completed experiments in the log")
    registry = root / "experiments/registry.csv"
    with registry.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    for item in completed:
        start, end = item["start"], item["end"]
        folder = root / "experiments" / f"{item['id']}-{start[:10]}-{end[:10]}"
        folder.mkdir(exist_ok=True)
        item["interpretation"] = "exploratory_development_comparison"
        (folder / "metrics.json").write_text(json.dumps(item, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        metric = item["metrics"]
        record = {"experiment_id": item["id"], "status": "platform_development_comparison",
                  "factor_kind": item["kind"], "code_sha256": item["source_sha256"],
                  "start_date": start, "end_date": end, "ic_mean": metric["ic_mean"],
                  "ic_ir": metric["ic_ir"], "sharpe_ratio": metric["sharpe_ratio"],
                  "turnover": metric["turnover"], "max_drawdown": metric["max_drawdown"],
                  "runtime_seconds": item["factor_summary"]["compute_seconds"] + item["evaluation_seconds"],
                  "notes": f"direction={item['direction']}; min_valid_minutes=5; gifp_eval.{item.get('evaluation_version', 'unknown')}; exploratory"}
        rows = [row for row in rows if not (row["experiment_id"] == item["id"] and
                (not row["start_date"] or (row["start_date"] == start and row["end_date"] == end and row["code_sha256"] == item["source_sha256"])))]
        rows.append(record)
    with registry.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = root / "experiments/2024-01-2024-02-platform-summary.log"
    summary.write_text(log, encoding="utf-8")
    print(json.dumps({"imported": [item["id"] for item in completed], "in_progress": current["id"] if current else None}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    import_log(parser.parse_args().log)
