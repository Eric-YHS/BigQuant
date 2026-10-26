"""Accept actual mature holdout selections, final refits and portable heads."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='87963bba6fe7a6487f6de597327fb3d00aaca6eea671db55d08936dd3b12e1b2'
_path=Path(__file__).with_name('import_zr_full135.py');_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The complete model acceptance dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_validate=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_model')
_changes=dict(cap=0,trees=0,leaves=0,plan=0,provenance=0,trainer=0)
for _node in ast.walk(_validate):
    if isinstance(_node,ast.Compare) and ast.unparse(_node.left)=="model['num_boost_round']":
        if ast.literal_eval(_node.comparators[0])!=120:raise ValueError('Review the fixed tree cap boundary')
        _node.comparators[0]=ast.Constant(value=240);_changes['cap']+=1
    elif isinstance(_node,ast.Compare) and ast.unparse(_node.left)=='len(trees)':
        if ast.literal_eval(_node.comparators[0])!=120:raise ValueError('Review the fixed head count boundary')
        _node.comparators[0]=ast.parse("entry['early_stopping_audits'][name]['selected_rounds']",mode='eval').body
        _changes['trees']+=1
    elif isinstance(_node,ast.Call) and isinstance(_node.func,ast.Name) and _node.func.id=='verify_tree':
        next(k for k in _node.keywords if k.arg=='max_leaves').value=ast.Constant(value=31);_changes['leaves']+=1
_verify=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_provenance')
for _node in ast.walk(_verify):
    if isinstance(_node,ast.Assign) and isinstance(_node.targets[0],ast.Name):
        if _node.targets[0].id=='expected_fields':
            _node.value.elts.append(ast.Constant(value='early_stopping_policy'));_changes['plan']+=1
        elif _node.targets[0].id=='expected' and isinstance(_node.value,ast.Call):
            _node.value.keywords.append(ast.keyword(arg='round_selection',value=ast.Name(id='POLICY',ctx=ast.Load())))
            _changes['provenance']+=1
    elif isinstance(_node,ast.Constant) and _node.value=='scripts/train_zr_full135.py':
        _node.value='scripts/train_zr_earlystop.py';_changes['trainer']+=1
if _changes!=dict(cap=1,trees=1,leaves=1,plan=1,provenance=1,trainer=1):
    raise ValueError('Review the complete early-stopping acceptance boundary')
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())
from train_zr_earlystop import PARAMS as BASE_PARAMS,POLICY,DEPENDENCY_SHA256 as TRAINER_DEPENDENCY_SHA256
MODEL_FIELDS=MODEL_FIELDS|{'round_selection'}
SEAL_FIELDS=SEAL_FIELDS|{'early_stopping_audits'}
_validate_fixed=validate_model
_verify_fixed=verify_provenance


def validate_model(model,features,history_window,num_threads=2):
    if model['round_selection']!=POLICY or history_window!='all_history':
        raise ValueError('The registered mature holdout policy differs')
    audits=_validate_fixed(model,features,history_window,num_threads)
    fields={'validation_start','training_rows','validation_rows','latest_training_origin','latest_training_endpoint',
        'earliest_validation_origin','latest_validation_origin','latest_validation_endpoint','selected_rounds',
        'validation_metric','best_validation_loss'}
    for record in model['seals']:
        cutoff=timestamp(record['cutoff']);split=cutoff-pd.DateOffset(months=6)
        if set(record['early_stopping_audits'])!=set(HEADS):raise ValueError('Audit all four actual head selections')
        for name,item in record['early_stopping_audits'].items():
            final_rows=record['training_rows'] if name=='gb' else record['classifier_audits'][name]['training_rows']
            if (set(item)!=fields or timestamp(item['validation_start'])!=split
                    or not positive(item['selected_rounds']) or not 1<=item['selected_rounds']<=240
                    or not positive(item['training_rows']) or not positive(item['validation_rows'])
                    or item['training_rows']+item['validation_rows']>final_rows
                    or item['validation_metric']!=('l2' if name=='gb' else 'binary_logloss')
                    or not finite(item['best_validation_loss']) or item['best_validation_loss']<0):
                raise ValueError('Invalid actual mature head selection evidence')
            origin,end=[timestamp(item[k]) for k in ['latest_training_origin','latest_training_endpoint']]
            earliest,latest,endpoint=[timestamp(item[k]) for k in
                ['earliest_validation_origin','latest_validation_origin','latest_validation_endpoint']]
            if not timestamp(record['earliest_origin'])<=origin<end<split<=earliest<=latest<endpoint<cutoff:
                raise ValueError('A training label crossed into its validation period')
            if latest>timestamp(record['latest_origin']) or endpoint>timestamp(record['latest_endpoint']):
                raise ValueError('A validation row lies outside the mature final refit')
    return audits


def verify_provenance(model,plan,plan_path):
    if plan.get('early_stopping_policy')!=POLICY:raise ValueError('The fixed selection plan differs')
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    for path in [ROOT/'scripts/train_zr_full135.py',folder/'train_zr_full135.py']:
        if sha(path)!=TRAINER_DEPENDENCY_SHA256:raise ValueError('The original mature training dependency differs')
    return _verify_fixed(model,plan,plan_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();import_parameters(args.parameters,args.plan)
