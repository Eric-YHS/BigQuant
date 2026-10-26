"""Build M053 with full135 GOSS heads and the unchanged causal assembler."""

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

import build_zr_full135 as original


if original.sha(Path(original.__file__))!='cef4c61890c6523483d4fa233f0ef6727cd3010245355c7fa581094d25f9974a':
    raise ValueError('The frozen full135 Notebook builder differs')
_function=ast.parse(inspect.getsource(original.build)).body[0]
for _node in ast.walk(_function):
    if isinstance(_node,ast.ImportFrom) and _node.module=='import_zr_full135':_node.module='import_zr_goss'
    elif isinstance(_node,ast.Constant):
        if _node.value=='full135_model_refit':_node.value='full135_goss_model'
        elif _node.value=='scripts/import_zr_full135.py':_node.value='scripts/import_zr_goss.py'
_namespace=dict(vars(original));_namespace['CANDIDATES']={'all_history':'M053'}
exec(compile(ast.Module(body=[_function],type_ignores=[]),'goss-fixed-notebook-builder','exec'),_namespace)
build=_namespace['build']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();build(args.parameters,args.plan)
