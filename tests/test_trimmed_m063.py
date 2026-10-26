import ast
import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from gifp_factor.trimmed_opinion_blend import trimmed_opinion_blend
from gifp_factor.baseline import _bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import shared_trimmed_m063 as contract
from build_trimmed_candidate import candidate_source
from run_full135_research import source, sha
from prepare_shared_trimmed_submission import aggregate_gates


def inputs():
    count = 30
    base = pd.DataFrame(dict(date=pd.to_datetime(['2025-01-02 10:00'] * count),
        instrument=['S%02d' % i for i in range(count)], factor=np.cos(np.arange(count) / 4)))
    components = base[['date', 'instrument']].copy()
    for j, name in enumerate(['lin', 'gb', 'clf5', 'clf12', 'clf25', 'book']):
        components['c_' + name] = np.sin(np.arange(count) / 3 + j / 4)
    return base, components


def independent_reference(base, components):
    columns = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']
    merged = base.merge(components, on=['date', 'instrument'], how='left')
    ordinal = np.empty((len(merged), 6))
    for j, column in enumerate(columns):
        values = merged[column].to_numpy()
        finite = values[np.isfinite(values)]
        for i, value in enumerate(values):
            if not np.isfinite(value):ordinal[i, j] = np.nan;continue
            average_rank = int((finite < value).sum()) + (int((finite == value).sum()) + 1) / 2
            ordinal[i, j] = (average_rank - .5) / len(finite)
    raw = np.asarray([np.mean(sorted(row)[1:5]) if np.isfinite(row).all() else np.nan for row in ordinal])
    def z(values):
        values = np.array(values, dtype=float)
        for _ in range(2):values = np.clip((values - np.nanmean(values)) / np.nanstd(values, ddof=1), -3, 3)
        return values
    return z(z(base.factor) + np.nan_to_num(z(raw)))


def test_fixed_ordinal_trimmed_formula_matches_independent_scalar_ranks():
    base, components = inputs()
    components.loc[0, ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']] = [1, 1, 1, 1, 1, 90]
    expected = independent_reference(base, components)
    actual = trimmed_opinion_blend(base, components)
    np.testing.assert_allclose(actual.factor, expected, atol=1e-12)


def test_per_head_positive_affine_calibration_is_irrelevant_and_ties_are_averaged():
    base, components = inputs()
    columns = ['c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']
    components[columns] = components[columns].round(1)
    original = trimmed_opinion_blend(base, components)
    changed = components.copy()
    for column, scale, shift in zip(columns, [2.,7.,.5,3.,11.,13.], [-100.,3.,8.,0.,-9.,10.]):
        changed[column] = changed[column] * scale + shift
    np.testing.assert_array_equal(original.factor, trimmed_opinion_blend(base, changed).factor)
    np.testing.assert_allclose(original.factor, independent_reference(base, components), atol=1e-12)


def test_future_sections_do_not_change_earlier_values_and_order_is_irrelevant():
    base, components = inputs()
    first = trimmed_opinion_blend(base, components)
    later_base = base.assign(date=pd.Timestamp('2025-01-02 10:15'), factor=base.factor * 100)
    later_components = components.assign(date=pd.Timestamp('2025-01-02 10:15'))
    later_components.iloc[:, 2:] *= 1e6
    full = trimmed_opinion_blend(pd.concat([base, later_base], ignore_index=True),
                               pd.concat([components, later_components], ignore_index=True))
    pd.testing.assert_frame_equal(first, full.loc[full.date.eq(base.date.iloc[0])].reset_index(drop=True))
    shuffled = trimmed_opinion_blend(base.sample(frac=1, random_state=7), components.sample(frac=1, random_state=11))
    np.testing.assert_allclose(first.factor, shuffled.factor, atol=1e-12)


def test_absent_model_and_partial_missing_opinions_keep_finite_official_grid():
    base, components = inputs()
    empty = components.iloc[:0]
    actual = trimmed_opinion_blend(base, empty)
    values = base.factor.to_numpy()
    for _ in range(2): values = np.clip((values - values.mean()) / values.std(ddof=1), -3, 3)
    np.testing.assert_allclose(actual.factor, values, atol=1e-12)
    components.loc[0, 'c_gb'] = np.nan
    partial = trimmed_opinion_blend(base, components)
    assert len(partial) == len(base) and np.isfinite(partial.factor).all()
    np.testing.assert_allclose(partial.factor, independent_reference(base, components), atol=1e-12)
    with pytest.raises(ValueError, match='unique'):
        trimmed_opinion_blend(pd.concat([base, base]), components)
    with pytest.raises(ValueError, match='finite'):
        trimmed_opinion_blend(base.assign(factor=np.nan), components)


def test_actual_frozen_complete_packaged_main_and_helper_proof():
    parent = source(ROOT / 'notebooks/candidates/M055/factor.ipynb')
    helper = (ROOT / 'src/gifp_factor/trimmed_opinion_blend.py').read_text(encoding='utf-8')
    generated = candidate_source(parent, helper)
    notebook = ROOT / 'notebooks/candidates/M063/factor.ipynb'
    assert sha(notebook) == contract.CANDIDATE_SHA
    assert source(notebook) == generated
    proof = contract.source_proof(parent, generated, helper)
    assert proof['complete_parent_source_equal'] and proof['actual_packaged_main_used']
    for changed in [generated.replace('start.normalize(),end)', 'start,end)'),
                    generated.replace('ordered[:, 1:5].mean(axis=1)', 'ordered[:, 0:6].mean(axis=1)')]:
        with pytest.raises(ValueError): contract.source_proof(parent, changed, helper)


def test_actual_packaged_main_uses_full_first_day_then_exact_intraday_clip():
    packaged = source(ROOT / 'notebooks/candidates/M063/factor.ipynb')
    tree = ast.parse(packaged)
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'trimmed_opinion_blend')
    main = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main'][-1]
    base, components = inputs(); base.date = pd.Timestamp('2025-01-02 10:00'); components.date = base.date
    calls = []
    def provider(frame):
        def provide(mapping, first, last):
            calls.append((mapping, first, last))
            return frame.loc[frame.date.between(first, last)].copy()
        return provide
    namespace = dict(np=np, pd=pd, _bounds=_bounds, _base_main=provider(base), tree_components_main=provider(components))
    exec(compile(ast.Module(body=[helper, main], type_ignores=[]), 'actual-M063-packaged-main', 'exec'), namespace)
    actual = namespace['main']({'bar1m': 'authorized'}, '2025-01-02 10:00', '2025-01-02')
    pd.testing.assert_frame_equal(actual, trimmed_opinion_blend(base, components))
    assert all(first == pd.Timestamp('2025-01-02') and last == pd.Timestamp('2025-01-03') - pd.Timedelta(microseconds=1)
               for mapping, first, last in calls)


def evidence_fixture():
    years = [dict(year=y, rows=100, sections=4000 if y < 2025 else 3376) for y in range(2021, 2026)]
    proof = dict(source='same'); native = dict(actual=True)
    capture = dict(status='complete', validation_kind='shared_kernel_replay', native_parent=native,
        coverage=dict(coverage_validated=True, sections=19376, rows=500, output_columns=['date', 'instrument', 'factor'], yearly_coverage=years),
        files=dict(M055=dict(file='M055.parquet', sha256='a' * 64, rows=500, sections=19376)),
        comparisons=[dict(label=label, start=start, end=end, rows=100, keys_equal=True, max_absolute_difference=0.)
            for label, start, end in [('early_scored', '2022-01-01 00:00:00', '2023-12-31 23:59:59'),
                                     ('late_scored', '2024-02-01 00:00:00', contract.SCOPE['end'])]])
    factors = dict(M055=dict(capture['files']['M055'], notebook_sha256=contract.PARENT_SHA),
        M063=dict(file='M063.parquet', sha256='b' * 64, notebook_sha256=contract.CANDIDATE_SHA,
            rows=500, sections=19376, coverage_validated=True, yearly_coverage=years))
    research = dict(status='complete', capture_state_sha256='c' * 64, validation_kind='shared_kernel_replay',
        source_proof=proof, parent_native=native, factor_caches=factors, completed=[])
    for window in contract.WINDOWS:
        for identity in ['M055', 'M063']:
            research['completed'].append(dict(case_id=identity + '-' + window['id'], experiment=identity,
                start=window['start'], end=window['end'], factor_sha256=factors[identity]['sha256'],
                notebook_sha256=factors[identity]['notebook_sha256'], rows=100, sections=100,
                metrics=dict.fromkeys(['ic_mean', 'ic_ir', 'sharpe_ratio', 'turnover', 'max_drawdown'], .1)))
    checks = dict(status='complete', research_state_sha256='d' * 64, source_proof=proof,
        notebook_sha256=contract.CANDIDATE_SHA, scored_factor=factors['M063'],
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        requests=[dict(request_id=r['id'], start=r['start'], end=r['end'], rows=100, coverage_validated=True,
            scored_input_comparison=dict(rows=100, max_absolute_difference=0.),
            checks=[dict(request=name, rows=100, max_absolute_difference=0.) for name in ['prefix', 'intraday_suffix']])
            for r in contract.REQUESTS])
    return [capture, dict(windows=contract.WINDOWS, design=contract.DESIGN), research,
            dict(requests=contract.REQUESTS, absolute_tolerance=1e-7), checks, native, proof, 'c' * 64, 'd' * 64]


def test_trimmed_preparer_requires_score_hashes_coverage_and_all_real_requests():
    args = evidence_fixture()
    assert aggregate_gates(*args)['sections'] == 19376
    mutations = [lambda a: a[2]['completed'][0].update(factor_sha256='f' * 64),
                 lambda a: a[2]['completed'][1]['metrics'].update(ic_mean=float('nan')),
                 lambda a: a[4]['requests'].pop(),
                 lambda a: a[4]['requests'][0]['scored_input_comparison'].update(max_absolute_difference=1e-6),
                 lambda a: a[0]['coverage']['yearly_coverage'].pop(),
                 lambda a: a[2].update(capture_state_sha256='f' * 64)]
    for mutate in mutations:
        changed = copy.deepcopy(args); mutate(changed)
        with pytest.raises(ValueError): aggregate_gates(*changed)
