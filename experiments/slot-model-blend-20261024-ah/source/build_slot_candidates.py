"""Embed reviewed team features and monthly causal Fama--MacBeth fitting."""

import ast
import argparse
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook

ROOT = Path(__file__).resolve().parents[1]


def nodes(path, predicate):
    source = path.read_text(encoding='utf-8')
    return '\n\n'.join(ast.get_source_segment(source, node) for node in ast.parse(source).body if predicate(node))


def build(refresh_unvalidated=False):
    original = ROOT/'experiments/zr_slotfm_v1/code'
    sql = nodes(original/'panel.py', lambda n: isinstance(n, ast.FunctionDef) and n.name in ('_sv','_no','_dist_depth','slot_sql'))
    features = nodes(original/'feat.py', lambda n: isinstance(n, ast.FunctionDef) and n.name in ('clean','roll','shift','tod_hist_mean','day_cummean','base_series'))
    helper = ('"""Feature primitives adapted from zr_slotfm_v1, commit f72e6b9."""\n'
              'import math\nimport numpy as np\nimport pandas as pd\n\n'+sql+'\n\n'+features.replace('NAN','np.nan')+'\n')
    (ROOT/'src/gifp_factor/slot_features.py').write_text(helper,encoding='utf-8')
    baseline = ROOT/'src/gifp_factor/baseline.py'
    common = nodes(baseline, lambda n: isinstance(n, ast.Import) or isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SECTION_TIMES' for t in n.targets)
                   or isinstance(n,ast.FunctionDef) and n.name in ('_bounds','_table','validate_factor','build_sql'))
    common = common.replace('def build_sql(', 'def _pressure_sql(',1)
    extension = nodes(ROOT/'src/gifp_factor/slot_model.py',lambda n: isinstance(n,(ast.Import,ast.Assign,ast.FunctionDef,ast.ClassDef)))
    prefix = common+'\n\n'+helper+'\n\n'+extension
    for name, weight in [('M003',0.),('M004',.25),('M005',0.),('M006',.25)]:
        target = ROOT/f'notebooks/candidates/{name}/factor.ipynb'
        if target.exists() and refresh_unvalidated:
            planned = any(case.get('experiment')==name for path in (ROOT/'configs').glob('*.json')
                          for case in json.loads(path.read_text(encoding='utf-8')).get('cases',[]))
            evaluated = any(case.get('experiment')==name for path in (ROOT/'experiments').glob('*/results.json')
                            for case in json.loads(path.read_text(encoding='utf-8')).get('completed',[]))
            if planned or evaluated or list((ROOT/'submissions').glob(f'{name}-*/manifest.json')):
                raise ValueError('Register a new identifier for planned or evaluated code')
            target.unlink()
        source = prefix+f'\n\nPRESSURE_WEIGHT = {weight!r}\n'
        write_notebook(name,'分时点成熟历史回归',source,{
            'kind':'causal_slot_model','pressure_weight':weight,'window_minutes':15,
            'feature_count':48,'training_market_days':127,'minimum_training_days':20,
            'minimum_label_names':180,'ridge':50.,'monthly_cutoff':'month_start',
            'training_source':'matured_injected_bar_prices','team_source_commit':'f72e6b9',
            'risk_exposures':'platform_evaluation_only','normalization':'point_in_time_pool_cross_section',
            'feature_primitive_sha256':hashlib.sha256(helper.encode()).hexdigest(),
            'model_source_sha256':hashlib.sha256((ROOT/'src/gifp_factor/slot_model.py').read_bytes()).hexdigest()})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-unvalidated',action='store_true')
    build(parser.parse_args().refresh_unvalidated)
