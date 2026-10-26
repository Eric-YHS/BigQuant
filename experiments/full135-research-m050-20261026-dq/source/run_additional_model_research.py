"""Run queue-input and GOSS variants through the fixed official comparison."""

import ast
import hashlib
from pathlib import Path
import sys


DEPENDENCY_SHA256='7c84be336153c792cc4cc6882ec609d2fbc3d2344cbf36d6d1e2a5547bd20a2b'
_path=Path(__file__).with_name('run_full135_research.py');_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The fixed full135 official research dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_count=0
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Set) and all(isinstance(i,ast.Constant) for i in _node.elts):
        if {i.value for i in _node.elts}=={'M048','M049','M051'}:
            _node.elts=[ast.Constant(value=i) for i in ['M050','M053']];_count+=1
if _count!=1:raise ValueError('Review the fixed research candidate boundary')
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())


if __name__=='__main__':run(sys.argv[1])
