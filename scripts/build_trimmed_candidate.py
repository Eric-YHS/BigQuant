"""Build the fixed M063 cross-head ordinal trimmed opinion estimator."""

import ast
from pathlib import Path

from build_round3_candidates import write_notebook
from build_zr_full135 import ROOT, notebook_code, sha


PARENT_SHA = 'aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'
DESIGN = dict(head_transform='per-date average-tie percentile (rank-.5)/finite_count', head_columns=['c_lin','c_gb','c_clf5','c_clf12','c_clf25','c_book'], stock_pool='discard minimum and maximum head percentiles; mean central four', cross_sectional_standardization_passes=2, cross_sectional_clip=3., base_weight=1., final_output_standardization_passes=2, fallback='M055 standardized M008 base before model availability')
MAIN = '''
def main(datasources,start_date,end_date):
    start,end = _bounds(start_date,end_date)
    base = _base_main(datasources,start.normalize(),end)
    components = tree_components_main(datasources,start.normalize(),end)
    result = trimmed_opinion_blend(base,components)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
'''


def candidate_source(parent, helper):
    function = next(n for n in ast.parse(helper).body if isinstance(n, ast.FunctionDef) and n.name == 'trimmed_opinion_blend')
    result = parent + '\n\n' + ast.get_source_segment(helper, function) + '\n' + MAIN
    compile(result, 'fixed-trimmed-model-opinions', 'exec')
    return result


def build():
    parent = ROOT / 'notebooks/candidates/M055/factor.ipynb'
    if sha(parent) != PARENT_SHA: raise ValueError('The fixed complete parent changed')
    helper = ROOT / 'src/gifp_factor/trimmed_opinion_blend.py'
    generated = candidate_source(notebook_code(parent)[0], helper.read_text(encoding='utf-8'))
    target = ROOT / 'notebooks/candidates/M063/factor.ipynb'
    if target.exists():
        if notebook_code(target)[0] != generated: raise ValueError('Frozen M063 differs; allocate another experiment')
    else:
        write_notebook('M063', '截面排序中间四项模型意见组合', generated, dict(kind='ordinal_trimmed_opinions',
            parent_notebook_sha256=PARENT_SHA, design=DESIGN, combination_source_sha256=sha(helper),
            original_model_parameters_preserved=True))
    print('M063', sha(target))


if __name__ == '__main__': build()
