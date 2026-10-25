import numpy as np
import pandas as pd
import pytest

from gifp_factor.team_tree import blend_components, blend_main


def test_generated_components_are_assigned_and_not_future_clamped():
    import ast
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'scripts/build_team_tree_candidates.py'
    import sys
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location('tree_builder', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        source = module.tree_source()
    finally:
        sys.path.pop(0)
    ast.parse(source)
    assert 'CZ[name][R] = np.where(pr, zc, np.nan)' in source
    assert 'row_seal = np.clip' not in source
    assert 'pd.Timestamp(year=seal, month=2, day=1)' in source
    assert "row_seal[row_seal >= 0]" in source
    main = ast.parse(source).body[0]
    compute = next(n for n in main.body if isinstance(n, ast.FunctionDef) and n.name == 'compute')
    loop = next(n for n in compute.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'sy')
    from types import SimpleNamespace
    context = dict(np=np, P=SimpleNamespace(N=4), row_seal=np.array([2024, 2024]),
                   present=np.ones((2, 4), dtype=bool), F=np.full((2, 4), np.nan),
                   CZ={k: np.full((2, 4), np.nan) for k in ['lin', 'gb']},
                   COMPONENTS=[('lin', 'linear', .5), ('gb', 'gbdt', .5)],
                   FEATURES=['signal'], LINEAR={(2024, 'lin'): {'signal': [1.] * 16}},
                   slot_idx=np.array([0, 1]), Z={'signal': np.array([[0., 1., 2., 3.], [3., 2., 1., 0.]])},
                   BOOK_WEIGHT=0., predict_trees=lambda X, key: X[:, 0] ** 2,
                   zscore=lambda X: (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True))
    exec(compile(ast.Module(body=[loop], type_ignores=[]), '<component loop>', 'exec'), context)
    assert np.isfinite(context['CZ']['lin']).all()
    assert np.isfinite(context['CZ']['gb']).all()
    np.testing.assert_allclose(context['F'], .5 * context['CZ']['lin'] + .5 * context['CZ']['gb'])


def frames():
    dates = pd.to_datetime(['2024-02-01 10:00', '2024-02-01 10:15', '2024-02-01 13:15'])
    base = pd.DataFrame([(d, str(i), float(i + j)) for j, d in enumerate(dates) for i in range(4)], columns=['date', 'instrument', 'factor'])
    tree = base.rename(columns={'factor': 'c_lin'})
    tree['c_gb'] = -tree.c_lin
    return base, tree


def test_missing_tree_falls_back_without_changing_pool():
    base, tree = frames()
    tree = tree.iloc[4:]
    out = blend_components(base, tree, {'base': .5, 'lin': .25, 'gb': .25})
    assert len(out) == len(base)
    assert np.isfinite(out.factor).all()
    assert out.iloc[:4].factor.mean() == pytest.approx(0)
    assert out.iloc[:4].factor.std() == pytest.approx(1)


def test_empty_untyped_tree_frame_supports_years_before_first_model():
    base, _ = frames()
    trees = pd.DataFrame(columns=['date','instrument','factor','c_lin','c_gb'])
    result = blend_components(base, trees, {'base': .75, 'lin': 0., 'gb': .25, 'delta_limit': 1.})
    assert len(result) == len(base)
    assert np.isfinite(result.factor).all()


def test_future_component_values_do_not_change_past_and_memory_resets_at_lunch():
    base, tree = frames()
    spec = {'base': .5, 'lin': .5, 'gb': 0., 'memory': .1}
    before = blend_components(base, tree, spec)
    tree.loc[tree.date.eq(pd.Timestamp('2024-02-01 13:15')), 'c_lin'] *= -100
    after = blend_components(base, tree, spec)
    np.testing.assert_array_equal(before.iloc[:8].factor, after.iloc[:8].factor)
    no_memory = blend_components(base, tree, dict(spec, memory=0.))
    np.testing.assert_array_equal(after.iloc[8:].factor, no_memory.iloc[8:].factor)


def test_intraday_wrapper_calculates_complete_first_day():
    base, tree = frames()
    calls = []
    def one(mapping, start, end):
        calls.append(start)
        return base
    def two(mapping, start, end):
        calls.append(start)
        return tree
    out = blend_main(one, two, {'bar1m': 'injected'}, '2024-02-01 10:15', '2024-02-01 15:00', {'base': .5, 'lin': .5, 'gb': 0., 'memory': .1})
    assert calls == [pd.Timestamp('2024-02-01')] * 2
    assert out.date.min() == pd.Timestamp('2024-02-01 10:15')


def test_duplicate_components_fail():
    base, tree = frames()
    with pytest.raises(ValueError, match='Duplicate'):
        blend_components(base, pd.concat([tree, tree]), {'base': .5, 'lin': .5, 'gb': 0.})


def test_date_only_end_includes_all_intraday_rows():
    base, tree = frames()
    out = blend_main(lambda *args: base, lambda *args: tree, {'bar1m': 'injected'},
                     '2024-02-01', '2024-02-01', {'base': .5, 'lin': .5, 'gb': 0.})
    assert len(out) == len(base)
    assert out.date.max() == pd.Timestamp('2024-02-01 13:15')


def test_tree_influence_is_bounded_when_components_disagree():
    from gifp_factor.team_tree import cross_section_zscore
    base, tree = frames()
    tree['c_gb'] *= 1000
    result = blend_components(base, tree, {'base': .75, 'lin': 0., 'gb': .25, 'delta_limit': 1.})
    difference = result.factor.to_numpy() - cross_section_zscore(base.factor, base.date)
    assert np.max(np.abs(difference)) <= .25 + 1e-12
    assert np.isfinite(result.factor).all()
