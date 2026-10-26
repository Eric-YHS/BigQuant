"""Accept the complete 2021 primary and two half-year comparisons."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='218520361093ca7960c44bfb5a1de03f2144e05dcb11006e376a32a647c5d988'
_path=Path(__file__).with_name('import_full135_research.py');_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!=DEPENDENCY_SHA256:raise ValueError('The complete research acceptance dependency differs')
_tree=ast.parse(_raw.decode('utf-8'))
_tree.body=[n for n in _tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_changes=0
for _n in ast.walk(_tree):
    if isinstance(_n,ast.Constant) and isinstance(_n.value,str) and 'PRIMARY24_25' in _n.value:
        _n.value=_n.value.replace('PRIMARY24_25','PRIMARY21');_changes+=1
if _changes!=1:raise ValueError('Review the 2021 primary identity')
exec(compile(_tree,str(_path),'exec'),globals())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('state');p.add_argument('--plan',required=True)
    a=p.parse_args();accept(a.state,a.plan)
