"""Build fixed full-v3 component ablations with mature parameter activation."""

import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook

ROOT = Path(__file__).resolve().parents[1]
FULL = dict(lin=.5,gb=1.,clf5=1.,clf12=1.,clf25=1.,book=.5)
SPECS = {
    'M036':dict(base_weight=1.,tree_weight=1.,component_weights=FULL,memory=0.),
    'M037':dict(base_weight=1.,tree_weight=1.,component_weights=dict(FULL,book=0.),memory=0.),
    'M038':dict(base_weight=1.,tree_weight=1.,component_weights=dict(FULL,clf5=0.,clf12=0.,clf25=0.),memory=0.),
    'M039':dict(base_weight=1.,tree_weight=1.,component_weights=FULL,memory=.15),
    'M040':dict(base_weight=0.,tree_weight=1.,component_weights=FULL,memory=0.),
}


def code_of(path):
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    return '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code')


def replace_once(source,old,new):
    if source.count(old) != 1:
        raise ValueError('Review full component source replacement: '+old[:100])
    return source.replace(old,new,1)


def tree_source():
    original = code_of(ROOT/'team_factors/zr_v3_strict_sealed/factor.ipynb')
    node = next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    source = ast.get_source_segment(original,node)
    source = replace_once(source,'def main(','def tree_components_main(')
    source = replace_once(source,'    LOOKBACK_DAYS = 14','    LOOKBACK_DAYS = 60')
    source = replace_once(source,'        row_seal = np.clip(row_year, SEALS[0], SEALS[-1])',
        '''        row_seal = np.full(len(row_year), -1, dtype=int)
        for seal in SEALS:
            row_seal[pd.DatetimeIndex(P.slots) >= pd.Timestamp(year=seal, month=2, day=1)] = seal''')
    source = replace_once(source,'        for sy in np.unique(row_seal):',
                          '        for sy in np.unique(row_seal[row_seal >= 0]):')
    source = replace_once(source,'        F = np.full((P.T, P.N), np.nan)',
        "        F = np.full((P.T, P.N), np.nan)\n        CZ = {name: np.full((P.T, P.N), np.nan) for name, _, _ in COMPONENTS}\n        CZ['book'] = np.full((P.T, P.N), np.nan)")
    source = replace_once(source,'                acc += weight * np.nan_to_num(zscore(comp))',
        '''                zc = np.nan_to_num(zscore(comp))
                acc += weight * zc
                CZ[name][R] = np.where(pr, zc, np.nan)''')
    source = replace_once(source,'                acc += BOOK_WEIGHT * np.nan_to_num(zscore(bk))',
        '''                zb = np.nan_to_num(zscore(bk))
                acc += BOOK_WEIGHT * zb
                CZ['book'][R] = np.where(pr, zb, np.nan)''')
    source = replace_once(source,"        result = result[(result['date'] >=",
        "        for name, values in CZ.items():\n            result['c_' + name] = values[tt, nn]\n        result = result[(result['date'] >=")
    source = replace_once(source,"        return result[['date', 'instrument', 'factor']].reset_index(drop=True)",
        "        return result[['date', 'instrument', 'factor', 'c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']].reset_index(drop=True)")
    source = replace_once(source,'    cs = pd.Timestamp(start_date)',
        '''    start, end = _bounds(start_date, end_date)
    clipped_start = max(start.normalize(), pd.Timestamp('2024-02-01'))
    if end < clipped_start:
        return pd.DataFrame({'date':pd.Series(dtype='datetime64[ns]'), 'instrument':pd.Series(dtype=str),
                             **{name:pd.Series(dtype=float) for name in
                                ['factor','c_lin','c_gb','c_clf5','c_clf12','c_clf25','c_book']}})
    cs = clipped_start''')
    source = replace_once(source,'    last = pd.Timestamp(end_date)','    last = end')
    source = replace_once(source,'    return pd.concat(outs, ignore_index=True)',
        "    result = pd.concat(outs, ignore_index=True)\n    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)")
    # Request normalization lives above compute: the warmup includes all source
    # slots of the first day, while final clipping preserves exact datetime ends.
    ast.parse(source)
    return source


def build():
    base = ROOT/'notebooks/candidates/M008/factor.ipynb'
    original = ROOT/'team_factors/zr_v3_strict_sealed/factor.ipynb'
    tree = tree_source()
    helper = (ROOT/'src/gifp_factor/zr_successor.py').read_text(encoding='utf-8')
    helper = '\n\n'.join(ast.get_source_segment(helper,n) for n in ast.parse(helper).body
                         if not isinstance(n,ast.ImportFrom))
    prefix = code_of(base)+'\n\n_base_main = main\n\n'+tree+'\n\n'+helper
    for identity,spec in SPECS.items():
        source = prefix+'\n\nBLEND_SPEC = '+repr(spec)+'''

def main(datasources,start_date,end_date):
    return blend_main(_base_main,tree_components_main,datasources,start_date,end_date,BLEND_SPEC)
'''
        write_notebook(identity,'完整成熟 v3 成分与 M008 固定组合',source,{
            'kind':'mature_full_v3_component_ablation','blend':spec,
            'base_notebook_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),
            'team_notebook_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),
            'parameter_availability':'seal_year_February_1','early_dates':'M008_fallback',
            'tree_lookback_calendar_days':60,'full_first_day':True,
            'source_math':'original raw weighted model sum plus 0.5 standardized slow book',
            'feature_audit':'tree-feature-audit-20261025-bv',
            'normalization':'outer original two-pass Pandas date cross-section clipped at 3',
            'end_date_convention':'date_only_includes_complete_day_datetime_exact',
        })


if __name__ == '__main__':
    build()
