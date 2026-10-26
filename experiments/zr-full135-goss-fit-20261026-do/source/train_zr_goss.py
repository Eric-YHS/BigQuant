"""Train full135 heads using fixed gradient-based one-side sampling."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054'
_path=Path(__file__).with_name('train_zr_full135.py')
_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The full five-head training dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
     and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
exec(compile(_tree,str(_path),'exec'),globals())
PARAMS=dict(PARAMS,data_sample_strategy='goss',top_rate=.2,other_rate=.1,bagging_fraction=1.,bagging_freq=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
