"""Run M047 native checks using the frozen refit checker and its full gates."""

import ast
import hashlib
from pathlib import Path
import sys

DEPENDENCY_SHA256={'run_zr_refit_checks.py':'221ab65c31845d3d47c22352f5df585105120ea4f476783c2b0e9d8cc5f06837'}
_base_path=Path(__file__).with_name('run_zr_refit_checks.py')
_bytes=_base_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256[_base_path.name]:
    raise ValueError('Frozen native-check dependency changed')
_tree=ast.parse(_bytes.decode('utf-8'))
_guards=[node for node in _tree.body if isinstance(node,ast.If)
         and isinstance(node.test,ast.Compare) and isinstance(node.test.left,ast.Name)
         and node.test.left.id=='__name__']
if len(_guards)!=1:
    raise ValueError('Review native-check CLI boundary')
_tree.body.remove(_guards[0])
_matches=[]
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Set) and all(isinstance(item,ast.Constant) for item in _node.elts):
        if {item.value for item in _node.elts}=={'M041','M042','M043','M044'}:
            _node.elts=[ast.Constant(value='M047')]
            _matches.append(_node)
if len(_matches)!=1:
    raise ValueError('Review the fixed candidate whitelist transformation')
ast.fix_missing_locations(_tree)
DERIVED_AST_SHA256=hashlib.sha256(ast.dump(_tree,include_attributes=False).encode()).hexdigest()
exec(compile(_tree,str(_base_path),'exec'),globals())
_validate_refit_plan=validate_plan


def validate_plan(plan):
    if plan.get('dependency_sha256')!=DEPENDENCY_SHA256:
        raise ValueError('Register the exact frozen native-check dependency')
    return _validate_refit_plan(plan)


if __name__=='__main__':
    run(sys.argv[1])
