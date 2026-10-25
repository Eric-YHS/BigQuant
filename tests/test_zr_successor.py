import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

from gifp_factor.baseline import _bounds
from gifp_factor.zr_successor import blend_components,blend_main,zscore_by_date

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
try:
    import build_zr_successor_candidates as BUILDER
finally:
    sys.path.pop(0)


def source_main():
    source = BUILDER.code_of(ROOT/'team_factors/zr_v3_strict_sealed/factor.ipynb')
    return source,next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main')


def compute_loop(main):
    compute = next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='compute')
    return next(n for n in compute.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='sy')


def test_actual_full_component_loop_preserves_original_raw_weighted_sum():
    _,old = source_main()
    new = ast.parse(BUILDER.tree_source()).body[0]
    rng = np.random.default_rng(7)
    values = rng.normal(size=(3,5))
    present = np.ones((3,5),dtype=bool)
    present[1,2] = False
    components = [('lin','linear',.5),('gb','gbdt',1.),('clf5','gbdt',1.),
                  ('clf12','gbdt',1.),('clf25','gbdt',1.)]
    def zscore(x):
        with np.errstate(all='ignore'):
            z = (x-np.nanmean(x,axis=1,keepdims=True))/np.nanstd(x,axis=1,keepdims=True)
            z = np.clip(z,-3,3)
            return (z-np.nanmean(z,axis=1,keepdims=True))/np.nanstd(z,axis=1,keepdims=True)
    def context():
        return dict(np=np,P=SimpleNamespace(N=5),row_seal=np.array([2024]*3),present=present,
                    COMPONENTS=components,FEATURES=['signal'],Z={'signal':values},
                    LINEAR={(2024,'lin'):{'signal':[1.]*16}},slot_idx=np.array([0,1,2]),
                    slow_book=values[::-1],BOOK_WEIGHT=.5,F=np.full((3,5),np.nan),
                    CZ={name:np.full((3,5),np.nan) for name in ['lin','gb','clf5','clf12','clf25','book']},
                    zscore=zscore,predict_trees=lambda x,key:(x[:,0]**2+int(key[1][3:] or 0))
                       if key[1].startswith('clf') else x[:,0]**3)
    old_context,new_context = context(),context()
    for node,scope in [(compute_loop(old),old_context),(compute_loop(new),new_context)]:
        exec(compile(ast.Module(body=[node],type_ignores=[]),'actual component loop','exec'),scope)
    np.testing.assert_allclose(old_context['F'],new_context['F'],rtol=0,atol=0,equal_nan=True)
    reassembled = sum(BUILDER.FULL[name]*value for name,value in new_context['CZ'].items())
    np.testing.assert_allclose(reassembled,new_context['F'],rtol=0,atol=0,equal_nan=True)
    assert all(np.isfinite(value[present]).all() for value in new_context['CZ'].values())
    assert all(np.isnan(value[~present]).all() for value in new_context['CZ'].values())


def frames():
    dates = pd.to_datetime(['2024-02-01 09:45','2024-02-01 10:00','2024-02-01 10:15',
                            '2024-02-01 11:30','2024-02-01 13:15','2024-02-02 09:45'])
    base = pd.DataFrame([(d,str(i),float(i*i+j*i)) for j,d in enumerate(dates) for i in range(5)],
                        columns=['date','instrument','factor'])
    tree = base[['date','instrument']].copy()
    for j,name in enumerate(BUILDER.FULL):
        tree['c_'+name] = np.sin(np.arange(len(tree))+j)
    return base,tree


def test_outer_ensemble_math_matches_original_two_pass_pandas_reference():
    base,tree = frames()
    result = blend_components(base,tree,BUILDER.SPECS['M036'])
    raw = sum(weight*tree['c_'+key] for key,weight in BUILDER.FULL.items())
    def original(values):
        grouped = values.groupby(base.date)
        z = ((values-grouped.transform('mean'))/grouped.transform('std').replace(0,np.nan)).clip(-3,3)
        grouped = z.groupby(base.date)
        return ((z-grouped.transform('mean'))/grouped.transform('std').replace(0,np.nan)).clip(-3,3)
    np.testing.assert_allclose(result.factor,original(base.factor)+original(raw),rtol=0,atol=0)


def test_no_model_early_dates_fall_back_for_all_five_specs():
    base,tree = frames()
    empty = pd.DataFrame(columns=tree.columns)
    for spec in BUILDER.SPECS.values():
        result = blend_components(base,empty,spec)
        np.testing.assert_array_equal(result.factor,zscore_by_date(base.factor,base.date))
        assert result[['date','instrument']].equals(base[['date','instrument']])


def test_inactive_component_missing_and_extra_keys_cannot_change_official_grid():
    base,tree = frames()
    tree.loc[:,'c_book'] = np.nan
    extra = tree.iloc[:1].copy()
    extra['instrument'] = 'outside'
    result = blend_components(base,pd.concat([tree,extra]),BUILDER.SPECS['M037'])
    assert result[['date','instrument']].equals(base[['date','instrument']])
    assert np.isfinite(result.factor).all()
    with pytest.raises(ValueError,match='unique'):
        blend_components(base,pd.concat([tree,tree.iloc[:1]]),BUILDER.SPECS['M037'])


def test_smoothing_stops_at_lunch_overnight_and_uses_only_previous_original_slot():
    base,tree = frames()
    plain = blend_components(base,tree,BUILDER.SPECS['M036'])
    smooth = blend_components(base,tree,BUILDER.SPECS['M039'])
    for at in ['2024-02-01 13:15','2024-02-02 09:45']:
        mask = plain.date.eq(pd.Timestamp(at))
        np.testing.assert_array_equal(plain.loc[mask,'factor'],smooth.loc[mask,'factor'])
    now,previous = plain.date.eq(pd.Timestamp('2024-02-01 10:15')),plain.date.eq(pd.Timestamp('2024-02-01 10:00'))
    np.testing.assert_allclose(smooth.loc[now,'factor'],.85*plain.loc[now,'factor'].to_numpy()+.15*plain.loc[previous,'factor'].to_numpy())


def test_intraday_suffix_and_date_only_end_use_complete_first_day():
    base,tree = frames()
    calls = []
    def one(mapping,start,end):
        calls.append((start,end))
        return base.loc[base.date.between(start,end)]
    def two(mapping,start,end):
        calls.append((start,end))
        return tree.loc[tree.date.between(start,end)]
    full = blend_main(one,two,{'bar1m':'injected'},'2024-02-01','2024-02-01',BUILDER.SPECS['M039'])
    suffix = blend_main(one,two,{'bar1m':'injected'},'2024-02-01 10:15','2024-02-01',BUILDER.SPECS['M039'])
    pd.testing.assert_frame_equal(suffix,full.loc[full.date.ge(pd.Timestamp('2024-02-01 10:15'))].reset_index(drop=True))
    assert all(start==pd.Timestamp('2024-02-01') for start,end in calls)
    assert full.date.max()==pd.Timestamp('2024-02-01 13:15')


def test_actual_early_tree_branch_returns_typed_empty_without_query(monkeypatch):
    query = lambda *a,**k: (_ for _ in ()).throw(AssertionError('Early dates must not query'))
    monkeypatch.setitem(sys.modules,'dai',SimpleNamespace(query=query))
    namespace = {'np':np,'pd':pd,'_bounds':_bounds}
    exec(BUILDER.tree_source(),namespace)
    result = namespace['tree_components_main']({'bar1m':'injected'},'2023-01-01','2024-01-31')
    assert result.empty
    assert result.date.dtype == np.dtype('datetime64[ns]')
    assert all(result[column].dtype==np.float64 for column in result if column.startswith('c_'))


def test_generated_source_preserves_all_models_and_strict_source_minutes():
    node = ast.parse(BUILDER.tree_source()).body[0]
    assignments = {n.targets[0].id:n.value for n in node.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    assert len(ast.literal_eval(assignments['GBDT']))==12
    assert len(ast.literal_eval(assignments['COMPONENTS']))==5
    assert ast.literal_eval(assignments['BOOK_WEIGHT'])==.5
    assert ast.literal_eval(assignments['LOOKBACK_DAYS'])==60
    assert "NOT IN ('1130','1500')" in ast.literal_eval(assignments['SLOT_SQL'])
    assert 'row_seal = np.clip' not in BUILDER.tree_source()


def test_all_final_notebooks_match_builder_and_share_identical_component_interface():
    base = BUILDER.code_of(ROOT/'notebooks/candidates/M008/factor.ipynb')
    helper = (ROOT/'src/gifp_factor/zr_successor.py').read_text(encoding='utf-8')
    helper = '\n\n'.join(ast.get_source_segment(helper,n) for n in ast.parse(helper).body
                         if not isinstance(n,ast.ImportFrom))
    prefix = base+'\n\n_base_main = main\n\n'+BUILDER.tree_source()+'\n\n'+helper
    reference = None
    for identity,spec in BUILDER.SPECS.items():
        path = ROOT/'notebooks/candidates'/identity/'factor.ipynb'
        source = BUILDER.code_of(path)
        expected = prefix+'\n\nBLEND_SPEC = '+repr(spec)+'''

def main(datasources,start_date,end_date):
    return blend_main(_base_main,tree_components_main,datasources,start_date,end_date,BLEND_SPEC)
'''
        assert source == expected
        tree = ast.parse(source)
        functions = {n.name:ast.get_source_segment(source,n) for n in tree.body
                     if isinstance(n,ast.FunctionDef) and n.name in
                     ['tree_components_main','blend_components','blend_main','zscore_by_date']}
        if reference is None:
            reference = functions
        assert functions == reference
