"""Build a standalone dated neural successor with the frozen M008 reference."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook
from build_zr_full135 import ROOT, PARENT_SHA, notebook_code, parent_features, sha


def replace_neural_source(source,model):
    if model['features']!=parent_features(source):
        raise ValueError('Neural feature order differs from the fixed parent')
    parsed=ast.parse(source)
    function=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    original_first_line=function.lineno
    # Remove the original learned tree/linear payloads before transforming the entrypoint.
    removed={'LINEAR','GBDT','COMPONENTS','BOOK_WEIGHT'}
    function.body=[n for n in function.body if not
        (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in removed for t in n.targets))
        and not (isinstance(n,ast.FunctionDef) and n.name in {'load_trees','predict_trees'})]
    function.name='neural_main'
    function.body[0]=ast.Expr(value=ast.Constant('Dated 135-feature neural model; strict causal source Bars.'))
    audit=(ROOT/'scripts/audit_tree_feature_availability.py').read_text(encoding='utf-8')
    audit_ast=ast.parse(audit)
    keep=next(n for n in audit_ast.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='KEEP64')
    normalizer=next(n for n in audit_ast.body if isinstance(n,ast.FunctionDef) and n.name=='normalize_training_storage')
    helper=ast.parse((ROOT/'src/gifp_factor/neural_model.py').read_text(encoding='utf-8'))
    networks={r['seal']:{k:r[k] for k in ('architecture','weights')} for r in model['seals']}
    additions=[keep,normalizer]+[n for n in helper.body if isinstance(n,ast.FunctionDef)]
    additions+=ast.parse('NETWORKS = '+repr(networks)).body
    compute=next(n for n in function.body if isinstance(n,ast.FunctionDef) and n.name=='compute')
    body_source=ast.unparse(compute)
    body_source=body_source.replace('P.S = S','P.S = normalize_training_storage(S)',1)
    body_source=body_source.replace('Z = {k: np.nan_to_num(zscore(B[k])) for k in FEATURES}',
        'Z = {k: np.nan_to_num(zscore(B[k])).astype(np.float32) for k in FEATURES}',1)
    first=body_source.index('    slow_book = ')
    last=body_source.index('    tt, nn = np.nonzero(present)',first)
    inference='''    present = np.zeros((P.T, P.N), bool)
    present[P.ti, P.ci] = True
    row_seal = np.full(P.T, -1, dtype=int)
    for seal in SEALS:
        row_seal[pd.DatetimeIndex(P.slots) >= pd.Timestamp(year=seal, month=2, day=1)] = seal
    F = np.full((P.T, P.N), np.nan)
    for sy in np.unique(row_seal[row_seal >= 0]):
        R = np.nonzero(row_seal == sy)[0]
        rr, nn = np.nonzero(present[R])
        X = np.empty((len(rr), len(FEATURES)+1), dtype=np.float32)
        for j, key in enumerate(FEATURES):
            X[:, j] = Z[key][R][rr, nn]
        X[:, len(FEATURES)] = slot_idx[R][rr]
        F[R[rr], nn] = predict_neural(X, NETWORKS[int(sy)], len(FEATURES))
'''
    body_source=body_source[:first]+inference+body_source[last:]
    a=body_source.index('    for name, values in CZ.items():')
    b=body_source.index('    result = result[',a)
    body_source=body_source[:a]+body_source[b:]
    old="return result[['date', 'instrument', 'factor', 'c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']].reset_index(drop=True)"
    if body_source.count(old)!=1:raise ValueError('Review the neural output boundary')
    body_source=body_source.replace(old,"return result[['date', 'instrument', 'factor']].reset_index(drop=True)")
    function.body=[ast.parse(body_source).body[0] if n is compute else n for n in function.body]
    function.body[1:1]=additions
    function_source=ast.unparse(ast.fix_missing_locations(function))
    function_source=function_source.replace("['factor', 'c_lin', 'c_gb', 'c_clf5', 'c_clf12', 'c_clf25', 'c_book']","['factor']")
    if any(name in function_source for name in ('GBDT','LINEAR','CZ','COMPONENTS','BOOK_WEIGHT')):
        raise ValueError('The neural entrypoint still references removed model heads')
    lines=source.splitlines()
    prefix='\n'.join(lines[:original_first_line-1])
    zscore=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='zscore_by_date')
    suffix=ast.get_source_segment(source,zscore)+'''

def main(datasources, start_date, end_date):
    start, end = _bounds(start_date, end_date)
    keys = ['date', 'instrument']
    base = _base_main(datasources, start.normalize(), end)
    prediction = neural_main(datasources, start.normalize(), end).rename(columns={'factor':'prediction'})
    result = base.merge(prediction, on=keys, how='left', validate='one_to_one')
    base_z = zscore_by_date(result.factor, result.date)
    neural_z = zscore_by_date(result.prediction, result.date)
    result['factor'] = base_z + np.nan_to_num(neural_z, nan=0.)
    if not np.isfinite(result.factor).all():
        raise ValueError('Neural successor contains nonfinite values')
    return result.loc[result.date.ge(start) & result.date.le(end), keys+['factor']].sort_values(keys).reset_index(drop=True)
'''
    # The original reference's top-level NumPy/Pandas imports remain in the prefix.
    changed=prefix+'\n\n'+function_source+'\n\n'+suffix
    ast.parse(changed)
    return changed


def build(parameters_path,plan_path):
    from import_zr_neural import import_parameters
    parameters_path,plan_path=Path(parameters_path),Path(plan_path)
    accepted=import_parameters(parameters_path,plan_path)
    if accepted['status']!='complete':return accepted
    parent=ROOT/'notebooks/candidates/M036/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen M036 parent differs')
    source,_=notebook_code(parent)
    model=json.loads(parameters_path.read_text(encoding='utf-8'))
    changed=replace_neural_source(source,model)
    metadata=dict(kind='dated_neural_model',parent_notebook_sha256=PARENT_SHA,
        training_plan_id=model['plan_id'],model_parameters_sha256=sha(parameters_path),
        training_provenance=model['provenance'],architecture=model['seals'][0]['architecture'],
        reference_model='M008',reference_weight=1.,neural_weight=1.,history_months=24,
        inference_precision='training storage; zscore float64 then float32; NumPy float64 forward')
    target=ROOT/'notebooks/candidates/M051/factor.ipynb'
    if target.exists():
        previous,previous_metadata=notebook_code(target)
        if previous!=changed or previous_metadata['model_parameters_sha256']!=sha(parameters_path):
            raise ValueError('Frozen M051 differs; allocate a new experiment')
    else:write_notebook('M051','135特征神经网络模型',changed,metadata)
    return dict(status='ready',candidate='M051',path=str(target),notebook_sha256=sha(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();print(json.dumps(build(args.parameters,args.plan)))
