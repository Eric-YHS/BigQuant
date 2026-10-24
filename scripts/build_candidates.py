"""Package exploratory factors as independent, single-entry Notebooks."""

import hashlib
from pathlib import Path

import nbformat


def build():
    root = Path(__file__).resolve().parents[1]
    original = nbformat.read(root / "notebooks/baseline_sql.ipynb", as_version=4)
    baseline = original.cells[1].source
    if baseline.count("def main(datasources, start_date, end_date):") != 1:
        raise ValueError("Expected one baseline entrypoint")
    for experiment, kind, direction in (("B002", "imbalance3", -1), ("F002", "depth_slope", 1),
                                        ("B003", "imbalance3_smooth3", -1), ("F005", "depth_slope_smooth3", 1),
                                        ("B004", "imbalance3_smooth3", -1), ("F006", "depth_slope_smooth3", 1)):
        folder = root / "notebooks/candidates" / experiment
        if (folder / "factor.ipynb").exists():
            print(f"Preserved frozen {experiment}")
            continue
        notebook = nbformat.from_dict(original)
        payload = baseline.replace("def main(datasources, start_date, end_date):", "def _compute_factor(datasources, start_date, end_date):", 1)
        payload += (
            f"\n\nFACTOR_KIND = {kind!r}\n"
            "\n\ndef main(datasources, start_date, end_date):\n"
            "    result = _compute_factor(datasources, start_date, end_date)\n"
            f"    result['factor'] *= {direction}\n"
            "    return result\n"
        )
        notebook.cells[0].source = f"# {experiment} · 探索候选\n\n因子类型 `{kind}`，方向 `{direction}`。在 GIFP 空间进行后续时间验证。"
        notebook.cells[1].source = payload
        notebook.metadata.gifp = {"experiment": experiment, "kind": kind, "direction": direction,
                                  "source_sha256": hashlib.sha256(payload.encode()).hexdigest(),
                                  "research_source_sha256": original.metadata.gifp.source_sha256}
        notebook.metadata.gifp["availability_policy"] = "exclude_1130_and_1500_source_bars"
        for index, cell in enumerate(notebook.cells):
            cell["id"] = f"{experiment.lower()}-{index:02d}"
        nbformat.validate(notebook)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "factor.ipynb").write_text(nbformat.writes(notebook), encoding="utf-8")
        print(f"Built {experiment}")


if __name__ == "__main__":
    build()
