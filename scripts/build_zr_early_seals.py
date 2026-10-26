"""Extend M036 with mature 2022/2023 heads and preserve its later predictions."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from build_round3_candidates import write_notebook
from build_zr_full135 import ROOT,PARENT_SHA,notebook_code,parent_features,model_literals,sha
from import_zr_early_seals import import_parameters


def replace_source(source,model):
    if model['features']!=parent_features(source) or [r['seal'] for r in model['seals']]!=[2022,2023]:
        raise ValueError('Expected exactly the two causally trained early135 parameter sets')
    parsed=ast.parse(source)
    entry=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    parent_entry=entry
    def assignment(name):
        return next(n for n in parent_entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name)
    early_linear,early_trees=model_literals(model)
    replacements=[]
    for name,extra in [('LINEAR',early_linear),('GBDT',early_trees)]:
        node=assignment(name);original=ast.literal_eval(node.value)
        if any(key in original for key in extra):raise ValueError('An early seal replaces original late parameters')
        original.update(extra)
        replacements.append((node.lineno,node.end_lineno,'    '+name+' = '+repr(original)))
    node=assignment('SEALS')
    replacements.append((node.lineno,node.end_lineno,'    SEALS = [2022, 2023, 2024, 2025, 2026]'))
    doc=entry.body[0]
    replacements.append((doc.lineno,doc.end_lineno,'    '+repr('Annual full135 models activate each February 1. Early heads use mature 2021/2022 history and training precision; original M036 heads and precision remain from February 2024.')))
    lines=source.splitlines()
    for first,last,value in sorted(replacements,reverse=True):lines[first-1:last]=[value]
    changed='\n'.join(lines)
    old="clipped_start = max(start.normalize(), pd.Timestamp('2024-02-01'))"
    if changed.count(old)!=1:raise ValueError('Review the first model availability boundary')
    changed=changed.replace(old,old.replace('2024-02-01','2022-02-01'),1)
    audit_path=ROOT/'scripts/audit_tree_feature_availability.py'
    if sha(audit_path)!='2dc2f82a4547780068b494b702028a15e7698cc588a6ed97929f5ecdea0ee164':
        raise ValueError('The fixed training precision implementation differs')
    audit=audit_path.read_text(encoding='utf-8');audit_tree=ast.parse(audit)
    keep=next(n for n in audit_tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='KEEP64')
    normalizer=next(n for n in audit_tree.body if isinstance(n,ast.FunctionDef) and n.name=='normalize_training_storage')
    constants={};exec(compile(ast.Module(body=[keep],type_ignores=[]),'early-storage-constants','exec'),constants)
    helper='    KEEP64 = '+repr(tuple(sorted(constants['KEEP64'])))+'\n'
    helper+='\n'.join('    '+line for line in ast.get_source_segment(audit,normalizer).splitlines())+'\n'
    entry=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    panel=next(n for n in entry.body if isinstance(n,ast.ClassDef) and n.name=='_Panel')
    lines=changed.splitlines();lines[panel.lineno-1:panel.lineno-1]=helper.splitlines()+[''];changed='\n'.join(lines)
    old='        Z = {k: np.nan_to_num(zscore(B[k])) for k in FEATURES}'
    addition='''
        Z_EARLY = None
        early_slots = ((pd.DatetimeIndex(P.slots) >= pd.Timestamp('2022-02-01'))
                       & (pd.DatetimeIndex(P.slots) < pd.Timestamp('2024-02-01')))
        if early_slots.any():
            early_panel = _Panel()
            early_panel.S = normalize_training_storage(P.S)
            for attribute in ['slots', 'inst', 'T', 'N', 'ti', 'ci']:
                setattr(early_panel, attribute, getattr(P, attribute))
            early_B = base_series(early_panel)
            Z_EARLY = {k: np.nan_to_num(zscore(early_B[k])).astype(np.float32) for k in FEATURES}
            del early_panel, early_B
'''
    if changed.count(old)!=1:raise ValueError('Review the unchanged original normalization boundary')
    changed=changed.replace(old,old+addition,1)
    entry=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    compute=next(n for n in entry.body if isinstance(n,ast.FunctionDef) and n.name=='compute')
    loop=next(n for n in compute.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='sy')
    lines=changed.splitlines();region='\n'.join(lines[loop.lineno-1:loop.end_lineno])
    if region.count('Z[k][R]')!=2:raise ValueError('Review both precise model input boundaries')
    region=region.replace('Z[k][R]','seal_Z[k][R]')
    old_matrix='X = np.empty((len(rr), len(FEATURES) + 1))'
    if region.count(old_matrix)!=1:raise ValueError('Review the original tree matrix boundary')
    region=region.replace(old_matrix,'X = np.empty((len(rr), len(FEATURES) + 1), dtype=np.float32 if sy < 2024 else np.float64)')
    region_lines=region.splitlines();region_lines.insert(1,'            seal_Z = Z_EARLY if sy < 2024 else Z')
    lines[loop.lineno-1:loop.end_lineno]=region_lines;changed='\n'.join(lines)
    compile(changed,'standalone-early-annual-models','exec')
    # Every existing annual parameter is preserved byte-for-byte as a Python value.
    new_entry=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name=='tree_components_main')
    for name in ['LINEAR','GBDT']:
        new=ast.literal_eval(next(n.value for n in new_entry.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name))
        before=ast.literal_eval(assignment(name).value)
        if {k:v for k,v in new.items() if k[0]>=2024}!=before:
            raise ValueError('An original late M036 parameter changed')
    return changed


def build(parameters_path,plan_path):
    parameters_path,plan_path=Path(parameters_path),Path(plan_path)
    accepted=import_parameters(parameters_path,plan_path)
    if accepted['status']!='complete':return accepted
    parent=ROOT/'notebooks/candidates/M036/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('Frozen M036 source differs')
    source,_=notebook_code(parent)
    model=json.loads(parameters_path.read_text(encoding='utf-8'))
    changed=replace_source(source,model)
    metadata=dict(kind='expanded_causal_annual_models',parent_notebook_sha256=PARENT_SHA,
        early_training_plan_id=model['plan_id'],early_model_parameters_sha256=sha(parameters_path),
        early_training_provenance=model['provenance'],annual_seals=[2022,2023,2024,2025,2026],
        original_late_parameters_preserved=True,early_precision='training storage then float32 inputs',
        late_precision='original M036',activation='seal_year_February_1')
    target=ROOT/'notebooks/candidates/M055/factor.ipynb'
    if target.exists():
        old,old_meta=notebook_code(target)
        if old!=changed or old_meta['early_model_parameters_sha256']!=sha(parameters_path):
            raise ValueError('Frozen M055 differs; allocate a new experiment')
    else:write_notebook('M055','补齐2022与2023年因果完整模型',changed,metadata)
    return dict(status='ready',candidate='M055',path=str(target),notebook_sha256=sha(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();print(json.dumps(build(args.parameters,args.plan)))
