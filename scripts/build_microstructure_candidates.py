"""Build independent candidates from reviewed functions with fixed hypotheses."""

import ast
import hashlib
from pathlib import Path

import nbformat


def build():
    root = Path(__file__).resolve().parents[1]
    baseline = (root / "src/gifp_factor/baseline.py").read_text(encoding="utf-8")
    extension = (root / "src/gifp_factor/microstructure.py").read_text(encoding="utf-8")
    base_tree, extension_tree = ast.parse(baseline), ast.parse(extension)
    helpers = [ast.get_source_segment(baseline, node) for node in base_tree.body
               if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign))
               or isinstance(node, ast.FunctionDef) and node.name in ("_bounds", "_table", "validate_factor", "main")]
    sql = next(ast.get_source_segment(extension, node) for node in extension_tree.body
               if isinstance(node, ast.FunctionDef) and node.name == "build_sql")
    for experiment, kind, direction, title in (
        ("F007", "quote_flow_smooth3", -1, "最优报价条件下的订单流压力取反"),
        ("F008", "relative_order_size_smooth3", 1, "前三档平均每笔委托量失衡"),
        ("F011", "relative_order_size_smooth3", -1, "前三档平均每笔委托量失衡取反"),
    ):
        target = root / f"notebooks/candidates/{experiment}/factor.ipynb"
        if target.exists():
            print(f"Preserved frozen {experiment}")
            continue
        # Keep exactly one public main function; direction is applied at its return.
        source = "\n\n".join(helpers) + "\n\n" + sql + f"\n\nFACTOR_KIND = {kind!r}\n"
        if direction != 1:
            old = '    return pd.concat(parts, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)'
            new = '    result = pd.concat(parts, ignore_index=True).sort_values(["date", "instrument"]).reset_index(drop=True)\n    result["factor"] *= -1\n    return result'
            if old not in source:
                raise ValueError("Main return changed; review the direction wrapper")
            source = source.replace(old, new, 1)
        notebook = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_markdown_cell(f"# {experiment} · {title}\n\n15 分钟窗口、最近三窗口状态；源数据按严格可用时间处理。"),
            nbformat.v4.new_code_cell(source),
        ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                     "language_info": {"name": "python"},
                     "gifp": {"experiment": experiment, "kind": kind, "direction": direction,
                              "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                              "baseline_source_sha256": hashlib.sha256(baseline.encode()).hexdigest(),
                              "extension_source_sha256": hashlib.sha256(extension.encode()).hexdigest(),
                              "availability_policy": "exclude_1130_and_1500_source_bars"}})
        for i, cell in enumerate(notebook.cells):
            cell.id = f"{experiment.lower()}-{i:02d}"
        nbformat.validate(notebook)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(nbformat.writes(notebook), encoding="utf-8")
        print(target)


if __name__ == "__main__":
    build()
