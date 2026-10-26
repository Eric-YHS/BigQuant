"""Build fixed bounded-opinion algorithms on the complete M055 model coverage."""

import ast
import hashlib
from pathlib import Path

from build_round3_candidates import write_notebook
from build_zr_full135 import ROOT,notebook_code,sha


PARENT_SHA='aa13698198b11fddd754b4bc793984b016e1b553380ea375321348a060fa6644'
SPECS={'M057':dict(mode='bounded_heads',scale=1.),'M058':dict(mode='bounded_heads',scale=2.)}


def candidate_source(parent,spec):
    helper=(ROOT/'src/gifp_factor/consensus_blend.py').read_text(encoding='utf-8')
    function=next(n for n in ast.parse(helper).body if isinstance(n,ast.FunctionDef) and n.name=='consensus_blend')
    code=ast.get_source_segment(helper,function)
    source=parent+'\n\n'+code+'\n\nCONSENSUS_SPEC = '+repr(spec)+'''

def main(datasources,start_date,end_date):
    start,end = _bounds(start_date,end_date)
    base = _base_main(datasources,start.normalize(),end)
    components = tree_components_main(datasources,start.normalize(),end)
    result = consensus_blend(base,components,CONSENSUS_SPEC)
    return result.loc[result.date.ge(start) & result.date.le(end)].reset_index(drop=True)
'''
    compile(source,'standalone-bounded-model-opinions','exec')
    return source


def build():
    parent=ROOT/'notebooks/candidates/M055/factor.ipynb'
    if sha(parent)!=PARENT_SHA:raise ValueError('The complete M055 model source changed')
    source,_=notebook_code(parent)
    for identity,spec in SPECS.items():
        changed=candidate_source(source,spec)
        target=ROOT/f'notebooks/candidates/{identity}/factor.ipynb'
        if target.exists():
            old,_=notebook_code(target)
            if old!=changed:raise ValueError('Frozen candidate differs; allocate a new experiment')
        else:write_notebook(identity,'逐模型有界意见组合',changed,dict(kind='bounded_model_opinions',
            parent_notebook_sha256=PARENT_SHA,spec=spec,
            combination_source_sha256=sha(ROOT/'src/gifp_factor/consensus_blend.py'),
            original_model_parameters_preserved=True))
        print(identity,sha(target))


if __name__=='__main__':build()
