"""Accept GOSS model parameters using the complete full135 causal gates."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='87963bba6fe7a6487f6de597327fb3d00aaca6eea671db55d08936dd3b12e1b2'
_path=Path(__file__).with_name('import_zr_full135.py');_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The full135 acceptance dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_changes=0
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Constant) and _node.value=='scripts/train_zr_full135.py':
        _node.value='scripts/train_zr_goss.py';_changes+=1
if _changes!=1:raise ValueError('Review the fixed complete training source boundary')
exec(compile(_tree,str(_path),'exec'),globals())
from train_zr_goss import PARAMS as BASE_PARAMS,DEPENDENCY_SHA256 as TRAINER_DEPENDENCY_SHA256
_verify=verify_provenance


def verify_provenance(model,plan,plan_path):
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    for path in [ROOT/'scripts/train_zr_full135.py',folder/'train_zr_full135.py']:
        if sha(path)!=TRAINER_DEPENDENCY_SHA256:raise ValueError('The frozen original training dependency differs')
    return _verify(model,plan,plan_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();import_parameters(args.parameters,args.plan)
