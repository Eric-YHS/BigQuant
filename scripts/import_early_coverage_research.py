"""Accept the complete early-year comparison with the original aggregate gates."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='218520361093ca7960c44bfb5a1de03f2144e05dcb11006e376a32a647c5d988'
_path=Path(__file__).with_name('import_full135_research.py');_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:raise ValueError('The complete aggregate acceptance dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_changes=0
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Constant) and isinstance(_node.value,str) and 'PRIMARY24_25' in _node.value:
        _node.value=_node.value.replace('PRIMARY24_25','PRIMARY22_23');_changes+=1
if _changes!=1:raise ValueError('Review the registered primary interval identity')
exec(compile(_tree,str(_path),'exec'),globals())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('state');parser.add_argument('--plan',required=True)
    args=parser.parse_args();accept(args.state,args.plan)
