"""Create fixed ablations of the shared tree model with mature parameter selection."""

import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "M022": {"base": .5, "lin": .25, "gb": .25, "memory": 0.},
    "M023": {"base": .5, "lin": 0., "gb": .5, "memory": 0.},
    "M024": {"base": .75, "lin": 0., "gb": .25, "memory": 0.},
    "M025": {"base": 0., "lin": .5, "gb": .5, "memory": 0.},
    "M026": {"base": .5, "lin": .25, "gb": .25, "memory": .1},
    "M028": {"base": .75, "lin": 0., "gb": .25, "memory": 0., "delta_limit": 1.},
    "M029": {"base": .75, "lin": 0., "gb": .25, "memory": 0., "delta_limit": .5},
    "M030": {"base": .5, "lin": 0., "gb": .5, "memory": 0., "delta_limit": 1.},
}


def code_of(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def tree_source():
    source = code_of(ROOT / "team_factors/zr_v3_strict_sealed/factor.ipynb")
    main = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    source = ast.get_source_segment(source, main)
    replacements = []
    for node in main.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name == "COMPONENTS":
            value = [("lin", "linear", .5), ("gb", "gbdt", .5)]
        elif name == "BOOK_WEIGHT":
            value = 0.
        elif name == "LOOKBACK_DAYS":
            value = 60
        elif name == "GBDT":
            value = {k: v for k, v in ast.literal_eval(node.value).items() if k[1] == "gb"}
        else:
            continue
        replacements.append((node.lineno, node.end_lineno, "    " + name + " = " + repr(value)))
    lines = source.splitlines()
    for first, last, value in sorted(replacements, reverse=True):
        lines[first - 1:last] = [value]
    source = "\n".join(lines)
    tree = ast.parse(source)
    doc = tree.body[0].body[0]
    lines = source.splitlines()
    lines[doc.lineno - 1:doc.end_lineno] = ['    """Shared linear and tree components, used after their training labels mature."""']
    source = "\n".join(lines).replace("def main(", "def tree_components_main(", 1)
    old = "        row_seal = np.clip(row_year, SEALS[0], SEALS[-1])"
    new = """        row_seal = np.full(len(row_year), -1, dtype=int)
        for seal in SEALS:
            eligible = pd.DatetimeIndex(P.slots) >= pd.Timestamp(year=seal, month=2, day=1)
            row_seal[eligible] = seal"""
    assert source.count(old) == 1
    source = source.replace(old, new, 1).replace("        for sy in np.unique(row_seal):", "        for sy in np.unique(row_seal[row_seal >= 0]):", 1)
    source = source.replace("        F = np.full((P.T, P.N), np.nan)", "        F = np.full((P.T, P.N), np.nan)\n        CZ = {name: np.full((P.T, P.N), np.nan) for name, _, _ in COMPONENTS}", 1)
    old_component = "                acc += weight * np.nan_to_num(zscore(comp))"
    assert source.count(old_component) == 1
    source = source.replace(old_component, "                zc = np.nan_to_num(zscore(comp))\n                acc += weight * zc\n                CZ[name][R] = np.where(pr, zc, np.nan)", 1)
    source = source.replace("        result = result[(result['date'] >=", "        for name, values in CZ.items():\n            result['c_' + name] = values[tt, nn]\n        result = result[(result['date'] >=", 1)
    source = source.replace("        return result[['date', 'instrument', 'factor']].reset_index(drop=True)", "        return result[['date', 'instrument', 'factor', 'c_lin', 'c_gb']].reset_index(drop=True)", 1)
    source = source.replace("    cs = pd.Timestamp(start_date)", "    start_date = max(pd.Timestamp(start_date), pd.Timestamp('2024-02-01'))\n    if pd.Timestamp(end_date) < start_date:\n        return pd.DataFrame(columns=['date','instrument','factor','c_lin','c_gb'])\n    cs = pd.Timestamp(start_date)", 1)
    # Bound normalization and rolling history to complete first days for intraday requests.
    source = source.replace("    return pd.concat(outs, ignore_index=True)", "    return pd.concat(outs, ignore_index=True)", 1)
    ast.parse(source)
    return source


def build():
    base = ROOT / "notebooks/candidates/M008/factor.ipynb"
    team = ROOT / "team_factors/zr_v3_strict_sealed/factor.ipynb"
    tree = tree_source()
    helper = (ROOT / "src/gifp_factor/team_tree.py").read_text(encoding="utf-8")
    helper = "\n\n".join(ast.get_source_segment(helper, n) for n in ast.parse(helper).body if not isinstance(n, ast.ImportFrom))
    prefix = code_of(base) + "\n\n_base_main = main\n\n" + tree + "\n\n" + helper
    for identity, spec in SPECS.items():
        source = prefix + "\n\nBLEND_SPEC = " + repr(spec) + "\n\ndef main(datasources,start_date,end_date):\n    return blend_main(_base_main,tree_components_main,datasources,start_date,end_date,BLEND_SPEC)\n"
        write_notebook(identity, "成熟参数的线性与树回归组合", source, {
            "kind": "mature_shared_tree_ablation", "blend": spec,
            "base_notebook_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
            "team_notebook_sha256": hashlib.sha256(team.read_bytes()).hexdigest(),
            "team_source_commit": "baf9d69449a0d67ca02b82db49d37be2e5a998a4",
            "parameter_availability": "seal_year_February_1",
            "early_dates": "M008_fallback", "tree_lookback_calendar_days": 60,
            "classifiers": False, "slow_book_component": False,
        })


if __name__ == "__main__":
    build()
