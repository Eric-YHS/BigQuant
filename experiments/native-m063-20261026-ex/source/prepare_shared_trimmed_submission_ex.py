"""Prepare unchanged M063 using the corrected EX native request evidence."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256 = 'dece511dc2a741ba4f3245250f48ad43e14a2314f35b1dd8d362505040dc7e25'
_path = Path(__file__).with_name('prepare_shared_trimmed_submission.py'); _raw = _path.read_bytes()
if hashlib.sha256(_raw).hexdigest() != DEPENDENCY_SHA256:
    raise ValueError('The strict frozen M063 preparation dependency differs')
_tree = ast.parse(_raw.decode('utf-8'))
_tree.body = [n for n in _tree.body if not (isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
    and isinstance(n.test.left, ast.Name) and n.test.left.id == '__name__')]
_changes = 0
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'shared_trimmed_m063_eu_plan.json':
        _node.value = 'shared_trimmed_m063_ex_plan.json'; _changes += 1
if _changes != 1: raise ValueError('Review the single corrected native-plan preparation boundary')
exec(compile(_tree, str(_path), 'exec'), globals())

from run_shared_trimmed_checks_ex import REQUESTS, validate_fixture_plan
_strict_prepare = prepare


def prepare(args):
    plan_path = ROOT / 'configs/shared_trimmed_m063_ex_plan.json'
    validate_fixture_plan(json.loads(plan_path.read_bytes()), ROOT / 'configs/shared_trimmed_m063_eu_plan.json')
    return _strict_prepare(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['capture', 'research', 'checks', 'parent-native']: parser.add_argument('--' + key + '-state', required=True)
    prepare(parser.parse_args())
