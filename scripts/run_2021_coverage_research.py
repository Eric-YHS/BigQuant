"""Compare added 2021 prefix models against their unchanged reference year."""

import ast
import hashlib
from pathlib import Path
import sys


_path=Path(__file__).with_name('run_early_coverage_research.py');_raw=_path.read_bytes()
DEPENDENCY_SHA256='61a2fcac93f83d4b36f16e3e58ad3e61a43a498015ad735e2c7d820ee9a6e472'
if hashlib.sha256(_raw).hexdigest()!=DEPENDENCY_SHA256:raise ValueError('The complete coverage research dependency changed')
_tree=ast.parse(_raw.decode('utf-8'))
_tree.body=[n for n in _tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_assignments=0
for _n in _tree.body:
    if isinstance(_n,ast.Assign) and isinstance(_n.targets[0],ast.Name):
        if _n.targets[0].id=='START':_n.value=ast.Constant(value='2021-01-01 00:00:00');_assignments+=1
        elif _n.targets[0].id=='END':_n.value=ast.Constant(value='2021-12-31 23:59:59');_assignments+=1
        elif _n.targets[0].id=='WINDOWS':
            _n.value=ast.parse("[dict(id='PRIMARY21',start=START,end=END),dict(id='H2021_1',start=START,end='2021-06-30 23:59:59'),dict(id='H2021_2',start='2021-07-01 00:00:00',end=END)]",mode='eval').body;_assignments+=1
for _n in ast.walk(_tree):
    if isinstance(_n,ast.Constant) and _n.value=='M055':_n.value='M056'
    if isinstance(_n,ast.Set) and all(isinstance(i,ast.Constant) for i in _n.elts) and {i.value for i in _n.elts}=={'run_early_coverage_research.py','run_full135_research.py','run_platform_validation.py'}:
        _n.elts.append(ast.Constant(value='run_2021_coverage_research.py'))
if _assignments!=3:raise ValueError('Review the 2021 calendar scope')
ast.fix_missing_locations(_tree)
exec(compile(_tree,str(_path),'exec'),globals())


if __name__=='__main__':run(sys.argv[1])
