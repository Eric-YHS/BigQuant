"""Build assembly-probe candidates on top of the frozen M060 kernel.

Supports three independent post-processing knobs applied to the pooled-consensus factor:
  alpha    - causal section-to-section smoothing for the same instrument
  coverage - keep only the top fraction of the section by |z| (conviction filter)
  tail_cubic - monotone cubic tail stretch (kept for completeness; already ruled out)

Usage: python scripts/build_probe_candidate.py spec.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "submissions/M060-20261026-prepared/M060.ipynb"

SNIPPET = '''
def _smooth_previous(values, dates, instruments, alpha):
    """Causal smoothing: z_t <- (1 - alpha) * z_t + alpha * z_{t-1} for the same instrument."""
    frame = pd.DataFrame({'d': dates, 'i': instruments, 'v': values})
    frame = frame.sort_values(['i', 'd'], kind='stable')
    previous = frame.groupby('i', sort=False)['v'].shift(1)
    frame['s'] = (1.0 - alpha) * frame['v'] + alpha * previous.fillna(frame['v'])
    return frame.sort_index()['s'].to_numpy()


def probe_blend(base, components, tree_weight, tail_cubic, alpha, coverage, min_names):
    keys = ['date', 'instrument']
    columns = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']
    if base.empty or base.duplicated(keys).any() or components.duplicated(keys).any():
        raise ValueError('Probe inputs require a nonempty unique reference and unique components')
    result = base[keys + ['factor']].merge(components[keys + columns], on=keys, how='left', validate='one_to_one')
    values = result[columns].astype(float).where(np.isfinite(result[columns]))
    available = values.notna().all(axis=1)
    grouped = values.groupby(result.date)
    percentiles = (grouped.rank(method='average') - .5) / grouped.transform('count').replace(0, np.nan)
    ordered = np.sort(percentiles.to_numpy(dtype=float), axis=1)
    pooled = ordered[:, 1:5].mean(axis=1)
    pooled[~available.to_numpy()] = np.nan

    def standardize(raw):
        series = pd.Series(np.asarray(raw, dtype=float))
        for _ in range(2):
            sections = series.groupby(result.date)
            series = ((series - sections.transform('mean')) / sections.transform('std').replace(0, np.nan)).clip(-3, 3)
        return series.to_numpy()

    base_z = standardize(result.factor)
    pooled_z = standardize(pooled)
    combined = base_z + float(tree_weight) * np.nan_to_num(pooled_z, nan=0.)
    section_available = available.groupby(result.date).transform('any').to_numpy()
    final_z = standardize(combined)

    stretch = float(tail_cubic)
    if not np.isfinite(stretch) or stretch < 0:
        raise ValueError('Tail stretch must be a finite nonnegative scalar')
    if stretch:
        final_z = standardize(final_z + stretch * final_z ** 3)

    level = float(alpha)
    if not np.isfinite(level) or not 0. <= level < 1.:
        raise ValueError('Alpha must be in [0, 1)')
    if level:
        final_z = standardize(_smooth_previous(final_z, result.date.to_numpy(),
                                               result.instrument.to_numpy(), level))

    factor = np.where(section_available, final_z, base_z)
    keep = np.ones(len(result), dtype=bool)
    share = float(coverage)
    if not np.isfinite(share) or not 0. < share <= 1.:
        raise ValueError('Coverage must be in (0, 1]')
    if share < 1.:
        magnitude = pd.Series(np.abs(factor)).groupby(result.date.to_numpy())
        keep = (magnitude.rank(pct=True, method='first') > 1. - share).to_numpy()
        sizes = pd.Series(keep).groupby(result.date.to_numpy()).sum()
        if int(sizes.min()) < int(min_names):
            raise ValueError('Coverage filter leaves too few names in a section')
    result['factor'] = factor
    result = result.loc[keep]
    if not np.isfinite(result.factor).all() or result.empty:
        raise ValueError('Probe predictions must be finite and nonempty')
    return result[keys + ['factor']].sort_values(keys).reset_index(drop=True)


def main(datasources, start_date, end_date):
    start, end = _bounds(start_date, end_date)
    base = _base_main(datasources, start.normalize(), end)
    components = tree_components_main(datasources, start.normalize(), end)
    result = probe_blend(base, components, TREE_WEIGHT, TAIL_CUBIC, ALPHA, COVERAGE, MIN_NAMES)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
'''


def code_sha(notebook: dict) -> str:
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    return hashlib.sha256(code.encode()).hexdigest()


def build(spec: dict) -> dict:
    candidate = spec["candidate"]
    tree_weight = float(spec.get("tree_weight", 2.0))
    tail_cubic = float(spec.get("tail_cubic", 0.0))
    alpha = float(spec.get("alpha", 0.0))
    coverage = float(spec.get("coverage", 1.0))
    min_names = int(spec.get("min_names", 120))
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    notebook = json.loads(PARENT.read_text(encoding="utf-8"))
    metadata = dict(notebook["metadata"])
    gifp = dict(metadata["gifp"])
    gifp.update(
        experiment=candidate,
        kind="assembly_probe",
        parent_notebook_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        parent_experiment="M060",
        assembly_design={
            "aggregation": "cross-sectional percentile of each sealed head, mean of the middle four",
            "tree_weight": tree_weight,
            "base_weight": 1.0,
            "tail_cubic": tail_cubic,
            "section_smoothing_alpha": alpha,
            "coverage_share": coverage,
            "coverage_min_names": min_names,
            "probe": spec.get("probe"),
            "model_kernel": "unchanged from M060",
        },
    )
    metadata["gifp"] = gifp
    notebook["metadata"] = metadata
    cell = (
        f"# {candidate} assembly: pooled consensus t={tree_weight:g}, "
        f"alpha={alpha:g}, coverage={coverage:g}\n"
        f"TREE_WEIGHT = {tree_weight!r}\n"
        f"TAIL_CUBIC = {tail_cubic!r}\n"
        f"ALPHA = {alpha!r}\n"
        f"COVERAGE = {coverage!r}\n"
        f"MIN_NAMES = {min_names!r}\n"
        f"{SNIPPET}\n"
    )
    notebook["cells"] = [
        {"cell_type": "markdown", "id": f"{candidate.lower()}-00", "metadata": {},
         "source": f"# {candidate} · {spec.get('title', '')}\n"},
        parent["cells"][1],
        {"cell_type": "code", "execution_count": None, "id": f"{candidate.lower()}-01",
         "metadata": {}, "outputs": [], "source": cell},
    ]
    dest = ROOT / "submissions" / spec["dest_dir"] / f"{candidate}.ipynb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(notebook, ensure_ascii=False, indent=1))
    kernel_parent = hashlib.sha256("".join(parent["cells"][1]["source"]).encode()).hexdigest()
    kernel_new = hashlib.sha256("".join(notebook["cells"][1]["source"]).encode()).hexdigest()
    return {
        "candidate": candidate,
        "dest": str(dest.relative_to(ROOT)),
        "bytes": dest.stat().st_size,
        "file_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "code_sha256": code_sha(notebook),
        "kernel_sha256": kernel_new,
        "model_cell_unchanged": kernel_parent == kernel_new,
        "crlf": dest.read_bytes().count(b"\r\n"),
        "alpha": alpha,
        "coverage": coverage,
    }


if __name__ == "__main__":
    print(json.dumps(build(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))), indent=1))
