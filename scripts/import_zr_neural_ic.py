"""Accept correlation-trained networks with the complete dated neural gates."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='70b832289e26928ce25b3805aa6484aeee67a74b664e639fcf51a6dc1b8f37c1'
_path=Path(__file__).with_name('import_zr_neural.py')
_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The complete neural acceptance dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_replaced={'train_zr_neural.py':0,'training_mse':0}
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Constant) and isinstance(_node.value,str):
        if _node.value=='scripts/train_zr_neural.py':_node.value='scripts/train_zr_neural_ic.py';_replaced['train_zr_neural.py']+=1
        elif _node.value=='training_mse':_node.value='training_loss';_replaced['training_mse']+=1
if _replaced!={'train_zr_neural.py':1,'training_mse':2}:
    raise ValueError('Review the correlation-model acceptance boundary')
exec(compile(_tree,str(_path),'exec'),globals())
from train_zr_neural_ic import PARAMS,DEPENDENCY_SHA256 as TRAINER_DEPENDENCY_SHA256
_validate=validate_model


def validate_model(model,plan,plan_path):
    folder=ROOT/'experiments'/plan['plan_id']/'source'
    for path in [ROOT/'scripts/train_zr_neural.py',folder/'train_zr_neural.py']:
        if sha(path)!=TRAINER_DEPENDENCY_SHA256:raise ValueError('Frozen dated-training dependency differs')
    audits=_validate(model,plan,plan_path)
    if any(e['sections']<=0 or not 0<=e['training_loss']<=2+1e-6 for s in audits for e in s['epochs']):
        raise ValueError('Invalid actual within-section correlation evidence')
    return audits


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parameters');parser.add_argument('--plan',required=True)
    args=parser.parse_args();result=import_parameters(args.parameters,args.plan)
    print(json.dumps({k:v for k,v in result.items() if k in {'status','plan_id','model_sha256','pending'}}))
