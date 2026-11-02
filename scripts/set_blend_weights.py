"""Append a weighted percentile-blend cell to a prepared candidate notebook.

Usage:
  python scripts/set_blend_weights.py --dir submissions/W042-...-prepared \
      --weights "c_lin=1.0,c_gb=0.15,c_clf5=2.4,c_clf12=1.5,c_clf25=0.4,c_book=1.0" \
      --base-weight 1.0 --tree-weight 2.0

Rewrites build.json (parent cells stay byte-identical; one new cell is appended).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

COLS = ["c_lin", "c_gb", "c_clf5", "c_clf12", "c_clf25", "c_book"]

TEMPLATE = '''# --- weighted percentile blend (appended cell) ---
BLEND_W = __WEIGHTS__
BLEND_BASE_W = __BASE__
BLEND_TREE_W = __TREE__

def _weighted_opinion_blend(base, components):
    keys = ['date', 'instrument']
    columns = __COLS__
    if base.empty or base.duplicated(keys).any() or components.duplicated(keys).any():
        raise ValueError('Weighted blend needs a unique reference and unique components')
    result = base[keys + ['factor']].merge(components[keys + columns], on=keys, how='left',
                                           validate='one_to_one')
    values = result[columns].astype(float).where(np.isfinite(result[columns]))
    available = values.notna().all(axis=1)
    grouped = values.groupby(result.date)
    percentiles = (grouped.rank(method='average') - .5) / grouped.transform('count').replace(0, np.nan)
    weight = np.array([BLEND_W[name] for name in columns], dtype=float)
    weight = weight / weight.sum()
    pooled = np.nansum(percentiles.to_numpy(dtype=float) * weight, axis=1)
    pooled[~available.to_numpy()] = np.nan

    def standardize(raw):
        series = pd.Series(np.asarray(raw, dtype=float))
        for _ in range(2):
            sections = series.groupby(result.date)
            series = ((series - sections.transform('mean'))
                      / sections.transform('std').replace(0, np.nan)).clip(-3, 3)
        return series.to_numpy()

    base_z = standardize(result.factor)
    pooled_z = standardize(pooled)
    combined = BLEND_BASE_W * base_z + BLEND_TREE_W * np.nan_to_num(pooled_z, nan=0.)
    section_available = available.groupby(result.date).transform('any').to_numpy()
    final_z = standardize(combined)
    result['factor'] = np.where(section_available, final_z, base_z)
    if not np.isfinite(result.factor).all():
        raise ValueError('Weighted blend must be finite')
    return result[keys + ['factor']].sort_values(keys).reset_index(drop=True)

def main(datasources, start_date, end_date):
    start, end = _bounds(start_date, end_date)
    base = _base_main(datasources, start.normalize(), end)
    components = tree_components_main(datasources, start.normalize(), end)
    result = _weighted_opinion_blend(base, components)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
'''


def code_sha(nb: dict) -> tuple[str, int]:
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    return hashlib.sha256(code.encode("utf-8")).hexdigest(), len(nb["cells"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--base-weight", type=float, default=1.0)
    ap.add_argument("--tree-weight", type=float, default=2.0)
    args = ap.parse_args()

    folder = Path(args.dir)
    build_path = folder / "build.json"
    build = json.loads(build_path.read_text(encoding="utf-8"))
    nb_path = folder / build["candidate"] + ".ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    weights = {}
    for part in args.weights.split(","):
        name, value = part.split("=")
        name = name.strip()
        if name not in COLS:
            raise SystemExit("unknown component: " + name)
        weights[name] = float(value)
    missing = [c for c in COLS if c not in weights]
    if missing:
        raise SystemExit("missing components: " + ",".join(missing))

    source = (TEMPLATE
              .replace("__WEIGHTS__", repr(weights))
              .replace("__BASE__", repr(float(args.base_weight)))
              .replace("__TREE__", repr(float(args.tree_weight)))
              .replace("__COLS__", repr(COLS)))
    nb["cells"].append({"cell_type": "code", "execution_count": None,
                        "metadata": {}, "outputs": [], "source": source.splitlines(True)})

    text = json.dumps(nb, ensure_ascii=False, indent=1)
    nb_path.write_text(text, encoding="utf-8")
    sha, cells = code_sha(nb)
    build.update({
        "cells": cells,
        "file_bytes": len(text.encode("utf-8")),
        "file_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "code_sha256": sha,
        "blend_weights": weights,
        "blend_base_weight": float(args.base_weight),
        "blend_tree_weight": float(args.tree_weight),
        "blend_source": "weighted percentile blend over the six sealed heads",
    })
    build_path.write_text(json.dumps(build, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"candidate": build["candidate"], "cells": cells,
                      "file_bytes": build["file_bytes"],
                      "code_sha256": build["code_sha256"],
                      "file_sha256": build["file_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
