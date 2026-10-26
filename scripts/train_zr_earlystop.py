"""Select tree counts on a mature six-month holdout, then refit each head."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054'
_path=Path(__file__).with_name('train_zr_full135.py');_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The complete mature five-head training dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_run=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
_changes={'output':0,'provenance':0,'record':0,'fit':0}
for _node in ast.walk(_run):
    if isinstance(_node,ast.Assign) and len(_node.targets)==1:
        _target=_node.targets[0]
        if isinstance(_target,ast.Name) and isinstance(_node.value,ast.Call) and isinstance(_node.value.func,ast.Name) and _node.value.func.id=='dict':
            if _target.id=='output':
                _node.value.keywords.append(ast.keyword(arg='round_selection',value=ast.Name(id='POLICY',ctx=ast.Load())))
                next(k for k in _node.value.keywords if k.arg=='num_boost_round').value=ast.Constant(value=240)
                _changes['output']+=1
            elif _target.id=='provenance':
                _node.value.keywords.append(ast.keyword(arg='round_selection',value=ast.Name(id='POLICY',ctx=ast.Load())))
                _changes['provenance']+=1
            elif _target.id=='record':
                _node.value.keywords.append(ast.keyword(arg='early_stopping_audits',value=ast.Dict(keys=[],values=[])))
                _changes['record']+=1
        elif (isinstance(_target,ast.Tuple) and isinstance(_node.value,ast.Call)
                and isinstance(_node.value.func,ast.Name) and _node.value.func.id=='fit_head'):
            _target.elts.append(ast.Name(id='selection_audit',ctx=ast.Store()))
            for name in ['origins','endpoints']:
                _node.value.keywords.append(ast.keyword(arg=name,value=ast.parse("arrays["+repr(name)+"]",mode='eval').body))
            _node.value.keywords.append(ast.keyword(arg='cutoff',value=ast.Name(id='cutoff',ctx=ast.Load())))
            _changes['fit']+=1
for _node in ast.walk(_run):
    if isinstance(_node,ast.For) and isinstance(_node.target,ast.Name) and _node.target.id=='head':
        _position=next(i for i,n in enumerate(_node.body) if isinstance(n,ast.Assign)
            and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='fit_head')
        _node.body[_position+1:_position+1]=ast.parse("record['early_stopping_audits'][head] = selection_audit").body
if _changes!={'output':1,'provenance':1,'record':1,'fit':1}:
    raise ValueError('Review the fixed early-stopping training boundary')
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())
_fit_fixed=fit_head
_run_fixed=run
POLICY=dict(validation_months=6,max_rounds=240,patience=40,final_fit='all mature rows',
    split_rule='train origin and endpoint before validation start; validation endpoint before annual seal')
PARAMS=dict(PARAMS,learning_rate=.05,num_leaves=31,lambda_l2=40.)


def fit_head(x,y,indices,params,causal,origins=None,endpoints=None,cutoff=None):
    import lightgbm as lgb
    indices=np.asarray(indices)
    if indices.ndim!=1 or indices.dtype.kind not in 'iu' or not len(indices) or len(np.unique(indices))!=len(indices):
        raise ValueError('Expected unique explicit mature training row indices')
    origins=np.asarray(origins,dtype='datetime64[ns]');endpoints=np.asarray(endpoints,dtype='datetime64[ns]')
    cutoff=pd.Timestamp(cutoff);split=cutoff-pd.DateOffset(months=POLICY['validation_months'])
    if (origins.shape!=(len(x),) or endpoints.shape!=origins.shape or np.isnat(origins).any() or np.isnat(endpoints).any()
            or (indices<0).any() or (indices>=len(x)).any() or len(x)!=len(y)
            or not (endpoints[indices]>origins[indices]).all()
            or not (origins[indices]<cutoff.to_datetime64()).all() or not (endpoints[indices]<cutoff.to_datetime64()).all()):
        raise ValueError('The selection or refit rows violate mature annual label boundaries')
    train=indices[(origins[indices]<split.to_datetime64())&(endpoints[indices]<split.to_datetime64())]
    validation=indices[origins[indices]>=split.to_datetime64()]
    if not len(train) or not len(validation):raise ValueError('The mature train/validation split is empty')
    if params['objective']=='binary' and any(set(np.unique(y[rows]))!={0.,1.} for rows in [train,validation]):
        raise ValueError('Both mature classifier partitions need both classes')
    metric='binary_logloss' if params['objective']=='binary' else 'l2'
    settings=dict(params,metric=metric)
    train_x,validation_x=np.asarray(x[train],dtype=np.float32),np.asarray(x[validation],dtype=np.float32)
    train_y,validation_y=np.asarray(y[train],dtype=np.float32),np.asarray(y[validation],dtype=np.float32)
    if not all(np.isfinite(v).all() for v in [train_x,validation_x,train_y,validation_y]):
        raise ValueError('Selection data must be finite')
    dataset=lgb.Dataset(train_x,train_y,free_raw_data=True)
    holdout=lgb.Dataset(validation_x,validation_y,reference=dataset,free_raw_data=True)
    model=lgb.train(settings,dataset,num_boost_round=POLICY['max_rounds'],valid_sets=[holdout],valid_names=['mature_holdout'],
        callbacks=[lgb.early_stopping(POLICY['patience'],first_metric_only=True,verbose=False),lgb.log_evaluation(0)])
    selected=int(model.best_iteration);score=float(model.best_score['mature_holdout'][metric])
    if not 1<=selected<=POLICY['max_rounds'] or not np.isfinite(score):
        raise ValueError('Invalid actual early-stopping selection')
    audit=dict(validation_start=str(split),training_rows=len(train),validation_rows=len(validation),
        latest_training_origin=str(pd.Timestamp(origins[train].max())),latest_training_endpoint=str(pd.Timestamp(endpoints[train].max())),
        earliest_validation_origin=str(pd.Timestamp(origins[validation].min())),latest_validation_origin=str(pd.Timestamp(origins[validation].max())),
        latest_validation_endpoint=str(pd.Timestamp(endpoints[validation].max())),selected_rounds=selected,
        validation_metric=metric,best_validation_loss=score)
    print(json.dumps(dict(event='early_stopping_selected',objective=params['objective'],**audit)),flush=True)
    del model,dataset,holdout,train_x,validation_x,train_y,validation_y;gc.collect()
    trees,difference=_fit_fixed(x,y,indices,settings,causal,num_boost_round=selected)
    return trees,difference,audit


def run(plan_path):
    plan=json.loads(Path(plan_path).read_text(encoding='utf-8'))
    if plan.get('early_stopping_policy')!=POLICY or plan.get('history_window')!='all_history':
        raise ValueError('Register the fixed mature holdout and all-history refit policy')
    return _run_fixed(plan_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
