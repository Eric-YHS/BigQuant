import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gifp_factor.round12_complement import consensus_components, consensus_main
from gifp_factor.team_tree import cross_section_zscore


SPEC = {'tree_weight': .25, 'delta_limit': .25}


def component_frames():
    dates = pd.to_datetime(['2024-02-01 10:00', '2024-02-01 10:15', '2024-02-01 13:15'])
    base = pd.DataFrame([(day, str(i), float(i)) for day in dates for i in range(4)],
                        columns=['date', 'instrument', 'factor'])
    tree = base[['date', 'instrument']].copy()
    reference = cross_section_zscore(base.factor, base.date)
    tree['c_lin'] = reference + np.tile([4., -4., 1., -1.], 3)
    tree['c_gb'] = reference + np.tile([2., 4., 2., -2.], 3)
    return base, tree, reference


def test_only_agreed_corrections_survive_with_the_smaller_magnitude():
    base, tree, reference = component_frames()
    out = consensus_components(base, tree, SPEC)
    np.testing.assert_allclose(out.factor.to_numpy() - reference, np.tile([.25, 0., .25, -.25], 3))
    tree.loc[tree.index % 4 == 0, 'c_lin'] = reference[tree.index % 4 == 0] + .2
    out = consensus_components(base, tree, SPEC)
    assert (out.factor.to_numpy() - reference)[0] == pytest.approx(.05)


def test_consensus_never_enlarges_or_reverses_the_bounded_tree_correction():
    base, tree, reference = component_frames()
    rng = np.random.default_rng(7461)
    for _ in range(20):
        tree[['c_lin', 'c_gb']] = rng.normal(0., 5., size=(len(tree), 2))
        change = consensus_components(base, tree, SPEC).factor.to_numpy() - reference
        parent_change = np.clip(.25 * (tree.c_gb.to_numpy() - reference), -.25, .25)
        assert (np.abs(change) <= np.abs(parent_change) + 1e-12).all()
        assert (change * parent_change >= -1e-12).all()


def test_missing_or_empty_models_keep_the_reference_and_pool():
    base, tree, reference = component_frames()
    for missing in [tree.iloc[:0], pd.DataFrame(columns=['date', 'instrument', 'c_lin', 'c_gb'])]:
        out = consensus_components(base, missing, SPEC)
        np.testing.assert_allclose(out.factor, reference)
        pd.testing.assert_frame_equal(out[['date', 'instrument']], base[['date', 'instrument']])
    tree.loc[0, 'c_lin'] = np.nan
    assert consensus_components(base, tree, SPEC).factor.iloc[0] == pytest.approx(reference[0])


def test_future_rows_and_other_stocks_future_values_do_not_change_the_past():
    base, tree, _ = component_frames()
    before = consensus_components(base, tree, SPEC)
    tree.loc[tree.date > pd.Timestamp('2024-02-01 10:00'), ['c_lin', 'c_gb']] *= -1000
    after = consensus_components(base, tree, SPEC)
    pd.testing.assert_frame_equal(before.iloc[:4], after.iloc[:4])


def test_main_uses_complete_first_day_and_date_only_end():
    base, tree, _ = component_frames()
    calls = []
    def provider(frame):
        def read(mapping, start, end):
            calls.append((mapping, start, end))
            return frame
        return read
    out = consensus_main(provider(base), provider(tree), {'bar1m': 'injected'},
                         '2024-02-01 10:15', '2024-02-01', SPEC)
    assert all(call[0] == {'bar1m': 'injected'} and call[1] == pd.Timestamp('2024-02-01') for call in calls)
    assert len(out) == 8
    assert out.date.min() == pd.Timestamp('2024-02-01 10:15')


def test_invalid_specs_and_duplicate_keys_fail():
    base, tree, _ = component_frames()
    for spec in [{'tree_weight': 0., 'delta_limit': .25}, {'tree_weight': .25, 'delta_limit': np.inf}]:
        with pytest.raises(ValueError):
            consensus_components(base, tree, spec)
    with pytest.raises(ValueError, match='Duplicate'):
        consensus_components(base, pd.concat([tree, tree]), SPEC)


def test_frozen_candidate_embeds_new_logic_and_preserves_component_sources():
    root = Path(__file__).resolve().parents[1]
    source = lambda identity: '\n'.join(''.join(c['source']) for c in json.loads(
        (root / f'notebooks/candidates/{identity}/factor.ipynb').read_text(encoding='utf-8'))['cells'] if c['cell_type'] == 'code')
    child, parent = source('M032'), source('M031')
    assert child.split('_base_main = main')[0] == parent.split('_base_main = main')[0]
    def tree_function(text):
        return ast.get_source_segment(text, next(node for node in ast.parse(text).body
            if isinstance(node, ast.FunctionDef) and node.name == 'tree_components_main'))
    assert tree_function(child) == tree_function(parent)
    assert 'blend_components = consensus_components' in child
    namespace = {'__name__': 'synthetic_candidate_loader'}
    exec(compile(child, '<M032>', 'exec'), namespace)
    base, tree, _ = component_frames()
    pd.testing.assert_frame_equal(namespace['blend_components'](base, tree, namespace['BLEND_SPEC']),
                                  consensus_components(base, tree, SPEC))
