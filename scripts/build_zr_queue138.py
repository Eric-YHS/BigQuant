"""Build M050 with complete learned heads and causal queue feature inference."""

import argparse
import ast
import copy
import inspect
import json
from pathlib import Path

import build_zr_full135 as original
from build_round3_candidates import write_notebook
from import_zr_queue138 import import_parameters


ROOT=original.ROOT
EXTRA=['signed_recovery15','recovery_strength15','quote_stable_fraction15']


def queue_helpers():
    base=ast.parse((ROOT/'src/gifp_factor/queue_replenishment.py').read_text(encoding='utf-8'))
    cloud=ast.parse((ROOT/'src/gifp_factor/queue_replenishment_cloud.py').read_text(encoding='utf-8'))
    transform=ast.parse((ROOT/'src/gifp_factor/queue_model_features.py').read_text(encoding='utf-8'))
    constants=['FEATURES','KEYS','QUALITY','SOURCE_FIELDS','SECTION_TIMES']
    nodes=[n for n in base.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in constants]
    nodes += [n for n in base.body if isinstance(n,ast.FunctionDef) and n.name in ['request_bounds','build_sql','validate_features']]
    nodes += [n for n in cloud.body if isinstance(n,ast.FunctionDef) and n.name in ['compute_vectorized','fetch_features']]
    nodes += [n for n in transform.body if isinstance(n,ast.FunctionDef) and n.name=='standardize_queue_inputs']
    rename={name:'QUEUE_'+name for name in constants}
    rename.update(dict(request_bounds='queue_request_bounds',build_sql='queue_validation_sql',
        validate_features='queue_validate_features',compute_vectorized='queue_compute_vectorized',
        fetch_features='queue_fetch_features',standardize_queue_inputs='queue_standardize_inputs'))
    class Rename(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            node.name=rename.get(node.name,node.name);return self.generic_visit(node)
        def visit_Name(self,node):
            node.id=rename.get(node.id,node.id);return node
        def visit_Attribute(self,node):
            if isinstance(node.value,ast.Name) and node.value.id=='_base':
                if node.attr!='build_sql':raise ValueError('Review a new queue helper dependency')
                return ast.copy_location(ast.Name(id='queue_validation_sql',ctx=ast.Load()),node)
            return self.generic_visit(node)
    module=Rename().visit(ast.Module(body=copy.deepcopy(nodes),type_ignores=[]))
    fetch=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='queue_fetch_features')
    position=next(i for i,n in enumerate(fetch.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='raw')
    guard=ast.parse('''if raw.empty:
    columns=QUEUE_KEYS+QUEUE_FEATURES+(QUEUE_QUALITY if include_quality else [])
    return pd.DataFrame({key:pd.Series(dtype='datetime64[ns]' if key=='date' else 'int64' if key in ['instrument_id']+QUEUE_QUALITY else 'float64') for key in columns})
''').body[0]
    fetch.body.insert(position+1,guard)
    ast.fix_missing_locations(module)
    return ast.unparse(module)


def replace_source(source,model):
    if model['features']!=original.parent_features(source)+EXTRA:
        raise ValueError('Register the fixed135 inputs followed by exactly three queue inputs')
    if original.sha(ROOT/'scripts/build_zr_full135.py')!='cef4c61890c6523483d4fa233f0ef6727cd3010245355c7fa581094d25f9974a':
        raise ValueError('The original parameter and precision replacement source differs')
    function=ast.parse(inspect.getsource(original.replace_model_source)).body[0]
    guards=[n for n in function.body if isinstance(n,ast.If) and ast.unparse(n.test)=="model['features'] != parent_features(source)"]
    if len(guards)!=1:raise ValueError('Review the fixed feature-width replacement boundary')
    function.body.remove(guards[0])
    namespace=dict(vars(original))
    exec(compile(ast.Module(body=[function],type_ignores=[]),'queue138-parameter-replacement','exec'),namespace)
    audit=(ROOT/'scripts/audit_tree_feature_availability.py').read_text(encoding='utf-8')
    tree=ast.parse(audit)
    normalizer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='normalize_training_storage')
    keep=next(n for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='KEEP64')
    constants={};exec(compile(ast.Module(body=[keep],type_ignores=[]),'storage-constants','exec'),constants)
    changed=namespace['replace_model_source'](source,model,ast.get_source_segment(audit,normalizer),sorted(constants['KEEP64']))
    parsed=ast.parse(changed)
    entry=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    feature_node=next(n for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='FEATURES')
    lines=changed.splitlines();lines[feature_node.lineno-1:feature_node.end_lineno]=['    FEATURES = '+repr(model['features'])]
    changed='\n'.join(lines)
    old='Z = {k: np.nan_to_num(zscore(full135_B[k])).astype(np.float32) for k in FEATURES}'
    if changed.count(old)!=1:raise ValueError('Review the original normalized feature boundary')
    changed=changed.replace(old,old[:-1].replace('for k in FEATURES','for k in FEATURES[:135]')+'}',1)
    marker='        del full135_B, full135_panel'
    addition='''
        queue_parts=[]
        queue_start=t0
        while queue_start<=t1:
            queue_end=min((queue_start+pd.offsets.MonthEnd(0)).normalize(),t1)
            queue_first=queue_start.strftime('%Y-%m-%d 00:00:00')
            queue_last=queue_end.strftime('%Y-%m-%d 23:59:59')
            queue_raw=queue_fetch_features(datasources,queue_first,queue_last)
            if not queue_raw.empty:
                queue_parts.append(queue_standardize_inputs(queue_raw))
            queue_start=queue_end+pd.Timedelta(days=1)
        if not queue_parts:
            raise ValueError('No authorized queue observations for the model period')
        queue_inputs=pd.concat(queue_parts,ignore_index=True)
        id_map=S[['instrument_id','instrument']].drop_duplicates()
        if id_map.instrument_id.duplicated().any() or id_map.instrument.duplicated().any():
            raise ValueError('Ambiguous source instrument identity')
        queue_inputs=queue_inputs.merge(id_map,on='instrument_id',how='inner',validate='many_to_one')
        queue_ti=pd.DatetimeIndex(P.slots).get_indexer(pd.DatetimeIndex(queue_inputs.date))
        queue_ci=pd.Index(P.inst).get_indexer(queue_inputs.instrument)
        queue_valid=(queue_ti>=0)&(queue_ci>=0)
        for key in QUEUE_FEATURES:
            values=np.zeros((P.T,P.N),dtype=np.float32)
            values[queue_ti[queue_valid],queue_ci[queue_valid]]=queue_inputs.loc[queue_valid,key].to_numpy(dtype=np.float32)
            Z[key]=values
        del queue_parts,queue_inputs,queue_raw
'''
    if changed.count(marker)!=1:raise ValueError('Review the queue feature insertion boundary')
    changed=changed.replace(marker,marker+addition,1)
    parsed=ast.parse(changed)
    entry=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    panel=next(n for n in entry.body if isinstance(n,ast.ClassDef) and n.name=='_Panel')
    lines=changed.splitlines()
    lines[panel.lineno-1:panel.lineno-1]=['    '+line if line else '' for line in queue_helpers().splitlines()]+['']
    changed='\n'.join(lines)
    compile(changed,'standalone-queue138','exec')
    return changed


def build(parameters_path,plan_path):
    parameters_path,plan_path=Path(parameters_path),Path(plan_path)
    accepted=import_parameters(parameters_path,plan_path)
    if accepted['status']!='complete':return accepted
    parent=ROOT/'notebooks/candidates/M036/factor.ipynb'
    if original.sha(parent)!=original.PARENT_SHA:raise ValueError('Frozen feature parent differs')
    source,_=original.notebook_code(parent)
    model=json.loads(parameters_path.read_text(encoding='utf-8'))
    context=model['provenance']['cache_context']['augmentation']
    for key in ['queue_helper','model_features']:
        item=context[key]
        if original.sha(ROOT/'src/gifp_factor'/item['path'])!=item['sha256']:
            raise ValueError('Current queue inference helper differs from training: '+key)
    queue_plan=json.loads((ROOT/'configs'/context['queue_plan']['path']).read_text(encoding='utf-8'))
    item=queue_plan['helper']
    if original.sha(ROOT/'src/gifp_factor'/item['path'])!=item['sha256']:
        raise ValueError('Current vectorized queue inference differs from training')
    changed=replace_source(source,model)
    metadata=dict(kind='queue138_model_refit',parent_notebook_sha256=original.PARENT_SHA,
        training_plan_id=model['plan_id'],model_parameters_sha256=original.sha(parameters_path),
        training_provenance=model['provenance'],history_window='24months',features=model['features'],
        queue_observation_threshold=8,queue_normalization=model['provenance']['cache_context']['augmentation']['normalization'])
    target=ROOT/'notebooks/candidates/M050/factor.ipynb'
    if target.exists():
        old,old_metadata=original.notebook_code(target)
        if old!=changed or old_metadata['model_parameters_sha256']!=original.sha(parameters_path):
            raise ValueError('Frozen M050 differs; allocate a new experiment')
    else:write_notebook('M050','135特征加订单簿补量输入重训',changed,metadata)
    return dict(status='ready',candidate='M050',path=str(target),notebook_sha256=original.sha(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();print(json.dumps(build(args.parameters,args.plan)))
