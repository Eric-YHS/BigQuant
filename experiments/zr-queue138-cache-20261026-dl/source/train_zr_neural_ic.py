"""Fit the same dated network by mean within-section correlation."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='7c67fc9e278bdb4a9b8f7ae2aa2f72f0a90ed566f98005c6840594547a959a51'
_path=Path(__file__).with_name('train_zr_neural.py')
_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The fixed neural training dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.FunctionDef) and n.name=='fit_network')
    and not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
             and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_calls=[n for n in ast.walk(_tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='fit_network']
if len(_calls)!=1:raise ValueError('Review the fixed dated neural fitting boundary')
_calls[0].keywords.append(ast.keyword(arg='origins',value=ast.parse("arrays['origins']",mode='eval').body))
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())
PARAMS=dict(PARAMS,objective='mean_cross_sectional_correlation',batch_sections=16)


def correlation_loss(prediction,target,group_index,group_count):
    import torch
    count=torch.zeros(group_count,dtype=prediction.dtype).scatter_add_(0,group_index,torch.ones_like(prediction))
    mean_p=torch.zeros_like(count).scatter_add_(0,group_index,prediction)/count
    mean_y=torch.zeros_like(count).scatter_add_(0,group_index,target)/count
    p=prediction-mean_p[group_index];y=target-mean_y[group_index]
    covariance=torch.zeros_like(count).scatter_add_(0,group_index,p*y)
    variance_p=torch.zeros_like(count).scatter_add_(0,group_index,p*p)
    variance_y=torch.zeros_like(count).scatter_add_(0,group_index,y*y)
    if not bool(((count>=3)&(variance_y>1e-8)).all()):
        raise ValueError('Correlation training requires at least three nonconstant targets per section')
    correlations=covariance/torch.sqrt(variance_p.clamp_min(1e-8)*variance_y)
    return 1.-correlations.mean()


def fit_network(x,y,indices,helper,feature_count=135,params=None,origins=None):
    import torch
    from threadpoolctl import threadpool_limits
    settings=dict(PARAMS if params is None else params)
    indices=np.asarray(indices)
    if (indices.ndim!=1 or indices.dtype.kind not in 'iu' or not len(indices)
            or (indices<0).any() or (indices>=len(x)).any() or len(np.unique(indices))!=len(indices)
            or len(x)!=len(y) or x.shape[1]!=feature_count+1):
        raise ValueError('Explicit finite aligned training rows are required')
    origins=np.asarray(origins,dtype='datetime64[ns]')
    if origins.shape!=(len(x),) or np.isnat(origins).any():
        raise ValueError('Correlation training requires explicit section timestamps')
    if settings['objective']!='mean_cross_sectional_correlation' or settings['batch_sections']!=16:
        raise ValueError('Register the fixed within-section correlation objective')
    order=indices[np.argsort(origins[indices],kind='stable')]
    starts=np.r_[0,np.flatnonzero(origins[order][1:]!=origins[order][:-1])+1]
    ends=np.r_[starts[1:],len(order)]
    groups=[order[a:b] for a,b in zip(starts,ends)]
    if min(map(len,groups))<3:raise ValueError('Training section has insufficient explicit stocks')
    torch.manual_seed(settings['seed']);torch.set_num_threads(settings['num_threads'])
    torch.use_deterministic_algorithms(True)
    network=torch.nn.Sequential(torch.nn.Linear(feature_count+16,64),torch.nn.Tanh(),torch.nn.Dropout(settings['dropout']),
        torch.nn.Linear(64,32),torch.nn.Tanh(),torch.nn.Linear(32,1))
    optimizer=torch.optim.AdamW(network.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    random=np.random.default_rng(settings['seed']);history=[]
    with threadpool_limits(limits=settings['num_threads']):
        for epoch in range(settings['epochs']):
            began=time.perf_counter();network.train();loss_sum=0.;section_count=0
            shuffled=random.permutation(len(groups))
            for first in range(0,len(groups),settings['batch_sections']):
                chosen=[groups[k] for k in shuffled[first:first+settings['batch_sections']]]
                batch=np.concatenate(chosen);group_index=np.repeat(np.arange(len(chosen)),list(map(len,chosen)))
                inputs=helper.neural_inputs(x[batch],feature_count)
                target=np.asarray(y[batch],dtype=np.float32)
                if not np.isfinite(target).all():raise ValueError('Nonfinite within-section target')
                prediction=network(torch.from_numpy(inputs)).ravel()
                loss=correlation_loss(prediction,torch.from_numpy(target),torch.from_numpy(group_index),len(chosen))
                if not torch.isfinite(loss):raise ValueError('Nonfinite correlation training loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(),5.,error_if_nonfinite=True);optimizer.step()
                loss_sum+=loss.item()*len(chosen);section_count+=len(chosen)
            record=dict(epoch=epoch+1,rows=len(indices),training_loss=loss_sum/section_count,
                sections=section_count,seconds=time.perf_counter()-began)
            history.append(record);print(json.dumps(dict(event='neural_correlation_epoch_complete',**record)),flush=True)
        network.eval();weights={}
        for number,layer in enumerate([network[0],network[3],network[5]],1):
            weights['w'+str(number)]=layer.weight.detach().numpy().T.tolist()
            weights['b'+str(number)]=layer.bias.detach().numpy().tolist()
        result=dict(architecture=dict(features=feature_count,slots=16,hidden=[64,32],activation='tanh'),weights=weights)
        sample=indices[np.random.default_rng(7).choice(len(indices),min(512,len(indices)),replace=False)]
        with torch.no_grad():actual=network(torch.from_numpy(helper.neural_inputs(x[sample],feature_count))).ravel().numpy()
        expected=helper.predict_neural(x[sample],result,feature_count)
        difference=float(np.max(np.abs(expected-actual)))
        if not np.isfinite(difference) or difference>1e-5:raise ValueError('Portable correlation-network export differs')
    result.update(epochs=history,export_max_absolute_difference=difference,training_rows=len(indices),torch_version=torch.__version__)
    del network,optimizer;gc.collect();return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
