"""Replace M036's five model heads with accepted full-135 annual refits."""

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

from build_round3_candidates import write_notebook


ROOT=Path(__file__).resolve().parents[1]
PARENT_SHA='73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757'
CANDIDATES={'all_history':'M048','24months':'M049'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def notebook_code(path):
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    source='\n'.join(''.join(cell['source']) for cell in value['cells'] if cell['cell_type']=='code')
    if hashlib.sha256(source.encode()).hexdigest()!=value['metadata']['gifp']['source_sha256']:
        raise ValueError('Parent Notebook source metadata differs')
    return source,value['metadata']['gifp']


def parent_features(source):
    function=next(node for node in ast.parse(source).body
        if isinstance(node,ast.FunctionDef) and node.name=='tree_components_main')
    values=[ast.literal_eval(node.value) for node in function.body if isinstance(node,ast.Assign)
        and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='FEATURES']
    if len(values)!=1 or len(values[0])!=135 or len(set(values[0]))!=135:
        raise ValueError('Expected the fixed 135-feature parent order')
    return values[0]


def model_literals(model):
    linear,trees={},{}
    for record in model['seals']:
        year=record['seal']
        linear[year,'lin']=record['linear']
        for name in ('gb','clf5','clf12','clf25'):
            arrays=[[tree[key] for key in ('feat','thr','left','right','leaf')]
                    for tree in record['trees'][name]]
            trees[year,name]=base64.b64encode(zlib.compress(json.dumps(arrays,
                separators=(',',':'),allow_nan=False).encode())).decode()
    return linear,trees


def replace_model_source(source,model,normalizer_source,keep64):
    """Keep the original request/SQL/assembler AST outside model precision changes."""
    parsed=ast.parse(source)
    functions=[node for node in parsed.body if isinstance(node,ast.FunctionDef)
               and node.name=='tree_components_main']
    if len(functions)!=1:
        raise ValueError('Expected one frozen full-v3 component entrypoint')
    function=functions[0]
    if model['features']!=parent_features(source):
        raise ValueError('Refit input order differs from the fixed parent')
    linear,trees=model_literals(model)
    replacements=[]
    for name,value in [('LINEAR',linear),('GBDT',trees)]:
        nodes=[node for node in function.body if isinstance(node,ast.Assign)
               and isinstance(node.targets[0],ast.Name) and node.targets[0].id==name]
        if len(nodes)!=1:raise ValueError('Expected one parent '+name+' payload')
        node=nodes[0]
        replacements.append((node.lineno,node.end_lineno,'    '+name+' = '+repr(value)))
    lines=source.splitlines()
    for first,last,text in sorted(replacements,reverse=True):lines[first-1:last]=[text]
    source='\n'.join(lines)
    normalizer=ast.parse(normalizer_source)
    if (len(normalizer.body)!=1 or not isinstance(normalizer.body[0],ast.FunctionDef)
            or normalizer.body[0].name!='normalize_training_storage'):
        raise ValueError('Embed the registered storage-normalization function')
    node=normalizer.body[0]
    node.name='normalize_full135_storage'
    helper='    KEEP64 = '+repr(tuple(keep64))+'\n'+'\n'.join('    '+line for line in ast.unparse(node).splitlines())+'\n\n'
    tree=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef)
              and node.name=='tree_components_main')
    panel=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='_Panel')
    lines=source.splitlines()
    lines[panel.lineno-1:panel.lineno-1]=helper.rstrip('\n').splitlines()+['']
    source='\n'.join(lines)
    old='        Z = {k: np.nan_to_num(zscore(B[k])) for k in FEATURES}'
    new='''        full135_panel = _Panel()
        full135_panel.S = normalize_full135_storage(P.S)
        for attribute in ['slots', 'inst', 'T', 'N', 'ti', 'ci']:
            setattr(full135_panel, attribute, getattr(P, attribute))
        full135_B = base_series(full135_panel)
        Z = {k: np.nan_to_num(zscore(full135_B[k])).astype(np.float32) for k in FEATURES}
        del full135_B, full135_panel'''
    if source.count(old)!=1:raise ValueError('Review the exact full-135 precision boundary')
    source=source.replace(old,new,1)
    old='                        X = np.empty((len(rr), len(FEATURES) + 1))'
    if source.count(old)!=1:raise ValueError('Review the exact tree input boundary')
    source=source.replace(old,old[:-1]+', dtype=np.float32)',1)
    ast.parse(source)
    return source


def build(parameters_path,plan_path):
    from import_zr_full135 import import_parameters
    parameters_path,plan_path=Path(parameters_path),Path(plan_path)
    if not parameters_path.is_file():
        result=dict(status='waiting',pending=['completed_full135_parameters'])
        print(json.dumps(result));return result
    accepted=import_parameters(parameters_path,plan_path)
    model=json.loads(parameters_path.read_text(encoding='utf-8'))
    parent=ROOT/'notebooks/candidates/M036/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen M036 parent differs')
    source,metadata=notebook_code(parent)
    audit=ROOT/'scripts/audit_tree_feature_availability.py'
    tree=ast.parse(audit.read_text(encoding='utf-8'))
    normalizer=next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                    and node.name=='normalize_training_storage')
    keep=next(node for node in tree.body if isinstance(node,ast.Assign)
              and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='KEEP64')
    namespace={}
    exec(compile(ast.Module(body=[keep],type_ignores=[]),'registered-storage-constants','exec'),namespace)
    keep64=namespace['KEEP64']
    normalizer_source=ast.get_source_segment(audit.read_text(encoding='utf-8'),normalizer)
    source=replace_model_source(source,model,normalizer_source,sorted(keep64))
    identity=CANDIDATES[model['history_window']]
    metadata=dict(metadata,kind='full135_model_refit',parent_notebook_sha256=PARENT_SHA,
        model_parameters_sha256=sha(parameters_path),training_plan_id=model['plan_id'],
        training_provenance=model['provenance'],history_window=model['history_window'],
        full135_feature_precision='training storage; zscore float64 then float32; tree matrix float32',
        parameters_importer_sha256=sha(ROOT/'scripts/import_zr_full135.py'))
    target=ROOT/f'notebooks/candidates/{identity}/factor.ipynb'
    if target.exists():
        previous,previous_metadata=notebook_code(target)
        expected=dict(metadata,experiment=identity,source_sha256=hashlib.sha256(source.encode()).hexdigest())
        if previous!=source or previous_metadata!=expected:
            raise ValueError('Existing full-135 candidate differs; allocate a new identifier')
    else:
        write_notebook(identity,'完整135特征年度模型重训',source,metadata)
    result=dict(status='ready',candidate=identity,path=str(target),notebook_sha256=sha(target),
                parameters_sha256=accepted['model_sha256'])
    print(json.dumps(result));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parameters')
    parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    build(args.parameters,args.plan)
