"""Build M059 by replacing the two early M055 gb payloads with accepted ranks."""

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

from build_round3_candidates import write_notebook
from build_zr_full135 import ROOT,notebook_code,parent_features,sha
from import_zr_early_rank import PARENT_SHA,import_parameters


def replace_source(source,model):
    if model['features']!=parent_features(source) or [r['seal'] for r in model['seals']]!=[2022,2023]:
        raise ValueError('Expected the two early rank heads in original feature order')
    parsed=ast.parse(source)
    entry=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    node=next(n for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='GBDT')
    before=ast.literal_eval(node.value);after=dict(before)
    for record in model['seals']:
        key=(record['seal'],'gb')
        if key not in before:raise ValueError('Original early gb head is absent')
        arrays=[[tree[k] for k in ('feat','thr','left','right','leaf')] for tree in record['trees']]
        after[key]=base64.b64encode(zlib.compress(json.dumps(arrays,separators=(',',':'),allow_nan=False).encode())).decode()
    lines=source.splitlines();lines[node.lineno-1:node.end_lineno]=['    GBDT = '+repr(after)]
    changed='\n'.join(lines)
    # Replacing the payload with its old value must restore the full parent AST exactly.
    reparsed=ast.parse(changed)
    new_entry=next(n for n in reparsed.body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    new_node=next(n for n in new_entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='GBDT')
    new_node.value=node.value
    if ast.dump(parsed)!=ast.dump(reparsed):raise ValueError('Source outside the two gb payloads changed')
    if {k:v for k,v in after.items() if k not in {(2022,'gb'),(2023,'gb')}}!={k:v for k,v in before.items() if k not in {(2022,'gb'),(2023,'gb')}}:
        raise ValueError('An unrelated model payload changed')
    compile(changed,'M059-standalone','exec');return changed


def build(parameters_path,plan_path):
    accepted=import_parameters(parameters_path,plan_path)
    if accepted['status']!='complete':return accepted
    parent=ROOT/'notebooks/candidates/M055/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen M055 differs')
    source,_=notebook_code(parent);model=json.loads(Path(parameters_path).read_text(encoding='utf-8'))
    changed=replace_source(source,model)
    metadata=dict(kind='early_symmetric_lambdarank',parent_notebook_sha256=PARENT_SHA,
        rank_training_plan_id=model['plan_id'],rank_parameters_sha256=sha(parameters_path),
        rank_training_provenance=model['provenance'],rank_design=model['design'],
        replacement_heads=[[2022,'gb'],[2023,'gb']],original_other_parameters_preserved=True)
    target=ROOT/'notebooks/candidates/M059/factor.ipynb'
    if target.exists():
        old,old_metadata=notebook_code(target)
        if old!=changed or old_metadata['rank_parameters_sha256']!=sha(parameters_path):raise ValueError('Frozen M059 differs; allocate a new identifier')
    else:write_notebook('M059','早期完整特征双向排序模型',changed,metadata)
    return dict(status='ready',candidate='M059',path=str(target),notebook_sha256=sha(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();print(json.dumps(build(args.parameters,args.plan)))
