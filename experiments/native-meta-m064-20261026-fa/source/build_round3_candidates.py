"""Preserve parent artifacts while creating fixed blends and window ablations."""

import ast
import hashlib
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]


def write_notebook(experiment, title, source, metadata):
    target = ROOT / f"notebooks/candidates/{experiment}/factor.ipynb"
    if target.exists():
        print(f"Preserved frozen {experiment}")
        return
    metadata.update(experiment=experiment, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    availability_policy="exclude_1130_and_1500_source_bars")
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f"# {experiment} · {title}"),
                                       nbformat.v4.new_code_cell(source)],
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}, "gifp": metadata})
    for i, cell in enumerate(nb.cells):
        cell.id = f"{experiment.lower()}-{i:02d}"
    nbformat.validate(nb)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(nbformat.writes(nb), encoding="utf-8")
    print(target)


def build():
    baseline = (ROOT / "src/gifp_factor/baseline.py").read_text(encoding="utf-8")
    micro = (ROOT / "src/gifp_factor/microstructure.py").read_text(encoding="utf-8")
    ensemble = (ROOT / "src/gifp_factor/ensemble.py").read_text(encoding="utf-8")
    helpers = [ast.get_source_segment(baseline, node) for node in ast.parse(baseline).body
               if isinstance(node, ast.Import) or isinstance(node, ast.Assign) and any(
                   isinstance(target, ast.Name) and target.id == "SECTION_TIMES" for target in node.targets)
               or isinstance(node, ast.FunctionDef) and node.name in ("_bounds", "_table", "validate_factor")]
    functions = []
    for module, renamed in ((baseline, "_pressure_sql"), (micro, "_micro_sql")):
        node = next(node for node in ast.parse(module).body if isinstance(node, ast.FunctionDef) and node.name == "build_sql")
        functions.append(ast.get_source_segment(module, node).replace("def build_sql(", f"def {renamed}(", 1))
    functions += [ast.get_source_segment(ensemble, node) for node in ast.parse(ensemble).body if isinstance(node, ast.FunctionDef)]
    prefix = "\n\n".join([*helpers, *functions])
    component_hashes = {name: hashlib.sha256((ROOT / f"notebooks/candidates/{name}/factor.ipynb").read_bytes()).hexdigest()
                        for name in ("B004", "F007", "F011")}
    for name, weights in (("C001", {"B004": 1., "F007": 1.}),
                          ("C002", {"B004": 1., "F011": 1.}),
                          ("C003", {"B004": 1., "F007": 1., "F011": 1.})):
        source = prefix + f"\n\nENSEMBLE_WEIGHTS = {weights!r}\n"
        write_notebook(name, "固定权重截面排名组合", source,
                       {"kind": "fixed_rank_ensemble", "weights": weights,
                        "component_notebook_sha256": {key: component_hashes[key] for key in weights},
                        "ensemble_source_sha256": hashlib.sha256(ensemble.encode()).hexdigest()})
    for name, parent, minutes in (("B005", "B004", 90), ("F009", "F007", 15), ("F010", "F007", 90)):
        path = ROOT / f"notebooks/candidates/{parent}/factor.ipynb"
        parent_nb = nbformat.read(path, as_version=4)
        source = parent_nb.cells[1].source
        old = "INTERVAL '30 minutes' PRECEDING"
        if source.count(old) != 1:
            raise ValueError("Review the parent's smoothing expression")
        source = source.replace(old, f"INTERVAL '{minutes - 15} minutes' PRECEDING", 1)
        source = source.replace("Three 15-minute bins represent the most recent 45 minutes", "Six 15-minute bins represent the most recent 90 minutes") if minutes == 90 else source
        write_notebook(name, f"{parent} 的 {minutes} 分钟窗口", source,
                       {"kind": "window_ablation", "parent_experiment": parent, "window_minutes": minutes,
                        "parent_notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "direction": parent_nb.metadata.gifp.direction})


if __name__ == "__main__":
    build()
