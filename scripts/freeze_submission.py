"""Freeze an existing built Notebook and source digest with a unique version name."""

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def freeze(name, experiment=None, plan_id="pressure45safe-20261023-d", environment=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use letters, digits, underscore or dash for the version name")
    root = Path(__file__).resolve().parents[1]
    if experiment and not re.fullmatch(r"[A-Za-z0-9_-]+", experiment):
        raise ValueError("Invalid experiment identifier")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", plan_id):
        raise ValueError("Invalid plan identifier")
    source = root / (f"notebooks/candidates/{experiment}/factor.ipynb" if experiment else "notebooks/baseline_sql.ipynb")
    notebook = json.loads(source.read_text(encoding="utf-8"))
    actual_source = ("".join(notebook["cells"][1]["source"]) if experiment else (root / "src/gifp_factor/baseline.py").read_text(encoding="utf-8")).encode()
    if notebook["metadata"]["gifp"]["source_sha256"] != hashlib.sha256(actual_source).hexdigest():
        raise ValueError("Rebuild the Notebook before freezing the changed source")
    evaluation = None
    dependencies = {"python": "3.11.8", "pandas": "2.2.1", "numpy": "1.26.4", "pyarrow": "13.0.0", "bigmodule": "0.1.0.post10+gd0777e3"}
    if environment:
        runtime = json.loads(Path(environment).read_text(encoding="utf-8"))
        dependencies = runtime["dependencies"]
        if not {"python", "pandas", "numpy", "pyarrow", "bigmodule"}.issubset(dependencies):
            raise ValueError("Incomplete environment record")
    elif experiment and plan_id != "pressure45safe-20261023-d":
        raise ValueError("Provide the observed platform environment for this validation plan")
    if experiment:
        evaluation_path = root / f"experiments/{plan_id}/results.json"
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        plan_files = [p for p in (root / "configs").glob("*.json")
                      if json.loads(p.read_text(encoding="utf-8")).get("plan_id") == plan_id]
        if len(plan_files) != 1 or hashlib.sha256(plan_files[0].read_bytes()).hexdigest() != evaluation["plan_sha256"]:
            raise ValueError("Evaluation plan fingerprint mismatch")
        plan = json.loads(plan_files[0].read_text(encoding="utf-8"))
        expected_cases = {item["case_id"] for item in plan["cases"] if item["experiment"] == experiment}
        matches = [item for item in evaluation["completed"] if item["experiment"] == experiment]
        if (evaluation["plan_id"] != plan_id or evaluation["status"] != "complete" or not expected_cases
                or len(matches) != len(expected_cases) or {item["case_id"] for item in matches} != expected_cases):
            raise ValueError("Finish every fixed validation case before freezing this candidate")
        notebook_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if any(item["notebook_sha256"] != notebook_hash for item in matches):
            raise ValueError("Evaluated Notebook hash differs from the submission")
        if any(cell.get("outputs") or cell.get("execution_count") is not None for cell in notebook["cells"] if cell["cell_type"] == "code"):
            raise ValueError("Clear Notebook outputs before platform evaluation and submission")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    folder = root / "submissions" / f"{name}-{now:%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / "factor.ipynb"
    shutil.copyfile(source, target)
    manifest = {
        "experiment_id": experiment or name,
        "created_at": now.isoformat(),
        "notebook_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "source_sha256": notebook["metadata"]["gifp"]["source_sha256"],
        "platform_run_status": "validated" if evaluation else "pending",
        "platform_submission_id": None,
        "platform_dependencies": dependencies if evaluation else None,
    }
    if evaluation:
        manifest["validation_plan"] = evaluation["plan_id"]
        manifest["validation_plan_sha256"] = evaluation["plan_sha256"]
        manifest["availability_policy"] = notebook["metadata"]["gifp"]["availability_policy"]
        if environment:
            shutil.copyfile(environment, folder / "environment.json")
        (folder / "evaluation.json").write_text(json.dumps(matches, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (folder / "README.md").write_text(
            f"# {experiment} 提交版本\n\n在比赛页选择此目录中的 `factor.ipynb`。文件与 {len(matches)} 组平台验证使用的 Notebook 字节一致。\n\n"
            "平台调用 `main(datasources, start_date, end_date)`，通过 `datasources[\"bar1m\"]` 读取当前阶段数据。"
            "本地调试单元格由 `if __name__ == '__main__':` 控制。\n\n"
            "运行记录见 `evaluation.json`，代码摘要、依赖与提交编号见 `manifest.json`。\n",
            encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--experiment")
    parser.add_argument("--plan", default="pressure45safe-20261023-d")
    parser.add_argument("--environment")
    args = parser.parse_args()
    freeze(args.name, args.experiment, args.plan, args.environment)
