"""Freeze a selected tree blend with the shared date-input convention."""

import argparse
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook


def build(parent, identity):
    root = Path(__file__).resolve().parents[1]
    path = root / f'notebooks/candidates/{parent}/factor.ipynb'
    nb = json.loads(path.read_text(encoding='utf-8'))
    source = ''.join(nb['cells'][1]['source'])
    old = "    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)\n    if end < start:\n        raise ValueError('End precedes start')"
    if source.count(old) == 1:
        source = source.replace(old, '    start, end = _bounds(start_date, end_date)', 1)
    elif '    start, end = _bounds(start_date, end_date)' not in source:
        raise ValueError('Review the selected blend entrypoint')
    merge = "    result = base[keys + ['factor']].merge(trees[keys + ['c_lin', 'c_gb']], on=keys, how='left', validate='one_to_one')"
    if source.count(merge) != 1:
        raise ValueError('Review missing component alignment')
    source = source.replace(merge, merge + "\n    result[['c_lin', 'c_gb']] = result[['c_lin', 'c_gb']].astype(float)", 1)
    metadata = dict(nb['metadata']['gifp'])
    for key in ['experiment', 'source_sha256']:
        metadata.pop(key, None)
    metadata.update(parent_experiment=parent, parent_notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    end_date_convention='date_only_includes_complete_day_datetime_exact',
                    early_model_empty_dtype='cast_aligned_component_columns_to_float_before_finite_checks')
    write_notebook(identity, '完整日期边界的成熟线性与树回归组合', source, metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('parent')
    parser.add_argument('identity')
    args = parser.parse_args()
    build(args.parent, args.identity)
