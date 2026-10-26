"""Extend M055 with mature 2021 prefix heads while retaining later models."""

import argparse
import ast
import json
from pathlib import Path

from build_round3_candidates import write_notebook
from build_zr_full135 import ROOT,notebook_code,model_literals,parent_features,sha
from import_zr_2021_prefix import import_parameters


PARENT_SHA='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'
STARTS={202105:'2021-06-01',202107:'2021-08-01',202110:'2021-11-01',2022:'2022-02-01',2023:'2023-02-01',2024:'2024-02-01',2025:'2025-02-01',2026:'2026-02-01'}


def replace_source(source,model):
    if model['features']!=parent_features(source) or [s['seal'] for s in model['seals']]!=[202105,202107,202110]:
        raise ValueError('Expected the three audited mature 2021 models')
    entry=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    linear,trees=model_literals(model);replacements=[]
    for name,extra in [('LINEAR',linear),('GBDT',trees)]:
        node=next(n for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name)
        original=ast.literal_eval(node.value)
        if any(k in original for k in extra):raise ValueError('A 2021 model replaces an existing parameter set')
        original.update(extra);replacements.append((node.lineno,node.end_lineno,'    '+name+' = '+repr(original)))
    node=next(n for n in entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='SEALS')
    replacements.append((node.lineno,node.end_lineno,'    SEALS = '+repr(list(STARTS))+'\n    MODEL_STARTS = '+repr(STARTS)))
    lines=source.splitlines()
    for first,last,text in sorted(replacements,reverse=True):lines[first-1:last]=text.splitlines()
    changed='\n'.join(lines)
    changes=[("clipped_start = max(start.normalize(), pd.Timestamp('2022-02-01'))", "clipped_start = max(start.normalize(), pd.Timestamp('2021-06-01'))"),
             ("pd.DatetimeIndex(P.slots) >= pd.Timestamp('2022-02-01')", "pd.DatetimeIndex(P.slots) >= pd.Timestamp('2021-06-01')"),
             ('pd.Timestamp(year=seal, month=2, day=1)', 'pd.Timestamp(MODEL_STARTS[seal])')]
    for old,new in changes:
        if changed.count(old)!=1:raise ValueError('Review the source activation boundary: '+old)
        changed=changed.replace(old,new,1)
    if changed.count('sy < 2024')!=2:raise ValueError('Review both early-model precision choices')
    changed=changed.replace('sy < 2024','(sy < 2024 or sy >= 100000)')
    compile(changed,'standalone-mature-2021-models','exec')
    return changed


def build(parameters_path,plan_path):
    accepted=import_parameters(parameters_path,plan_path)
    if accepted['status']!='complete':return accepted
    parent=ROOT/'notebooks/candidates/M055/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen M055 parent changed')
    source,meta=notebook_code(parent);model=json.loads(Path(parameters_path).read_bytes())
    changed=replace_source(source,model)
    metadata=dict(kind='expanded_mature_2021_models',parent_notebook_sha256=PARENT_SHA,
        prefix_training_plan_id=model['plan_id'],prefix_model_parameters_sha256=sha(parameters_path),
        prefix_training_provenance=model['provenance'],model_activations=STARTS,
        existing_parameters_preserved=True,early_model_precision='training storage then float32')
    target=ROOT/'notebooks/candidates/M056/factor.ipynb'
    if target.exists():
        old,_=notebook_code(target)
        if old!=changed:raise ValueError('Frozen M056 differs; allocate a new experiment')
    else:write_notebook('M056','补齐2021年成熟前缀模型',changed,metadata)
    print(json.dumps(dict(status='ready',candidate='M056',notebook_sha256=sha(target))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parameters');p.add_argument('--plan',required=True)
    a=p.parse_args();build(a.parameters,a.plan)
