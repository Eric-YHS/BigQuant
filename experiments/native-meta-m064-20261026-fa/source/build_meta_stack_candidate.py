"""Build complete M064 by appending accepted causal meta stacking to frozen M055."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
PARENT_SHA='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'
MAIN='''
def main(datasources,start_date,end_date):
    start,end = _bounds(start_date,end_date)
    base = _base_main(datasources,start.normalize(),end)
    components = tree_components_main(datasources,start.normalize(),end)
    fallback = blend_components(base,components,BLEND_SPEC)
    result = meta_stack_blend(base,components,fallback,META_STACK_MODEL)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
'''


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_source(parent,model,helper_source):
    parsed=ast.parse(helper_source)
    names=['meta_stack_inputs','meta_stack_blend']
    helpers=[next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in names]
    result=parent+'\n\n'+'\n\n'.join(ast.get_source_segment(helper_source,n) for n in helpers)+'\n\nMETA_STACK_MODEL = '+repr(model)+'\n'+MAIN
    compile(result,'M064-complete-causal-meta-stack','exec');return result


def source_proof(parent,candidate,model,helper_source):
    if candidate!=candidate_source(parent,model,helper_source):raise ValueError('M064 changed the frozen parent, exact helper, model payload or main')
    return dict(parent_notebook_sha256=PARENT_SHA,complete_parent_source_equal=True,actual_packaged_main_used=True,
        parent_source_sha256=hashlib.sha256(parent.encode()).hexdigest(),
        helper_source_sha256=hashlib.sha256(helper_source.encode()).hexdigest(),
        model_payload_sha256=hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        meta_training_plan_id=model['plan_id'],meta_training_provenance=model['provenance'])


def build(parameters_path,plan_path):
    from import_zr_meta_stack import import_parameters
    from build_zr_full135 import notebook_code
    from build_round3_candidates import write_notebook
    accepted=import_parameters(parameters_path,plan_path)
    if accepted['status']!='complete':return accepted
    parent=ROOT/'notebooks/candidates/M055/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen M055 parent differs')
    model=json.loads(Path(parameters_path).read_bytes());helper=ROOT/'src/gifp_factor/meta_stack.py'
    parent_code,_=notebook_code(parent);changed=candidate_source(parent_code,model,helper.read_text(encoding='utf-8'))
    metadata=dict(kind='causal_annual_meta_stack',parent_notebook_sha256=PARENT_SHA,meta_training_plan_id=model['plan_id'],
        meta_parameters_sha256=sha(parameters_path),meta_training_provenance=model['provenance'],design=model['design'],
        combination_source_sha256=sha(helper),original_model_parameters_preserved=True)
    target=ROOT/'notebooks/candidates/M064/factor.ipynb'
    if target.exists():
        previous,meta=notebook_code(target)
        if previous!=changed or meta['meta_parameters_sha256']!=sha(parameters_path):raise ValueError('Frozen M064 differs; allocate a new identifier')
    else:write_notebook('M064','因果年度模型意见学习组合',changed,metadata)
    return dict(status='ready',candidate='M064',path=str(target),notebook_sha256=sha(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();print(json.dumps(build(args.parameters,args.plan)))
