import ast
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def builder():
    sys.path.insert(0, str(ROOT / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location('current_tree_builder', ROOT / 'scripts/build_current_tree_candidate.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_m033_preserves_current_base_and_mature_tree_implementation():
    module = builder()
    source = module.notebook_source(ROOT / 'notebooks/candidates/M033/factor.ipynb')
    current = module.notebook_source(ROOT / 'notebooks/candidates/M027/factor.ipynb')
    tree = module.notebook_source(ROOT / 'notebooks/candidates/M031/factor.ipynb')
    assert source.startswith(current + '\n\n_current_main = main\n\n')
    assert module.extract_function(source, 'tree_components_main') == module.extract_function(tree, 'tree_components_main')
    assert module.extract_function(source, 'blend_main') == module.extract_function(tree, 'blend_main')
    assert module.extract_function(source, 'blend_components') == module.extract_function(tree, 'blend_components')
    namespace = {'__name__': 'candidate_test'}
    exec(compile(source, '<M033>', 'exec'), namespace)
    assert namespace['BLEND_SPEC'] == module.SPEC
    assert callable(namespace['main'])


def test_m033_uses_current_base_and_caps_tree_delta_without_future_dependence():
    module = builder()
    source = module.notebook_source(ROOT / 'notebooks/candidates/M033/factor.ipynb')
    functions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
                 and node.name in ['cross_section_zscore', 'blend_components']]
    namespace = {'np': np, 'pd': pd}
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<M033 synthetic>', 'exec'), namespace)
    dates = pd.to_datetime(['2024-02-01 10:00'] * 4 + ['2024-02-01 10:15'] * 4)
    current = pd.DataFrame({'date': dates, 'instrument': ['A', 'B', 'C', 'D'] * 2,
                            'factor': [4., 1., -2., 0., -4., -1., 2., 0.]})
    trees = current.rename(columns={'factor': 'c_gb'}).copy()
    trees['c_gb'] *= -20
    trees['c_lin'] = 0.
    before = namespace['blend_components'](current, trees, module.SPEC)
    base_z = namespace['cross_section_zscore'](current.factor, current.date)
    np.testing.assert_allclose(before.factor.to_numpy() - base_z,
                               np.clip(.25 * (trees.c_gb.to_numpy() - base_z), -.125, .125))
    trees.loc[trees.date.eq(pd.Timestamp('2024-02-01 10:15')), 'c_gb'] *= -100
    after = namespace['blend_components'](current, trees, module.SPEC)
    np.testing.assert_array_equal(before.iloc[:4].factor, after.iloc[:4].factor)
    early = namespace['blend_components'](current, trees.iloc[0:0], module.SPEC)
    np.testing.assert_allclose(early.factor, base_z)
