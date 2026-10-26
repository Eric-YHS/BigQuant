"""Run M063 native checks with the February 2022 trading-session fixture."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


PINNED = {
    'run_shared_trimmed_checks.py': '449f76823cbd051403b7d0400565bf84f72c0de73e417f1499126ab8b16a5fe4',
    'shared_trimmed_m063.py': 'ea2ac188906349afc86759d75f2a510f3fb2e9b02d09c0fc2e62adb136a4587c',
}
OLD_PLAN_SHA = '42f9aef6cf31ed9e0ee911791197eb862f1203f2ce5153fcbabddbe42e3bb52c'
SCRIPT_DIRECTORY = Path(__file__).resolve().parent
for _name, _digest in PINNED.items():
    if hashlib.sha256((SCRIPT_DIRECTORY / _name).read_bytes()).hexdigest() != _digest:
        raise ValueError('The frozen native date-fixture dependency differs: ' + _name)
_spec = importlib.util.spec_from_file_location('m063_original_eu_native', SCRIPT_DIRECTORY / 'run_shared_trimmed_checks.py')
_original = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_original)
REQUESTS = deepcopy(_original.REQUESTS)
REQUESTS[1] = dict(id='FIRST_EARLY_MODEL_2022', start='2022-02-07 00:00:00', end='2022-02-18 23:59:59',
    prefix_end='2022-02-10 23:59:59', suffix_start='2022-02-15 10:00:00')
CORRECTION = dict(original_plan_sha256=OLD_PLAN_SHA,
    reason='February 2022 first trading session follows the Spring Festival closure',
    original_request=deepcopy(_original.REQUESTS[1]), corrected_request=deepcopy(REQUESTS[1]))


def validate_fixture_plan(plan, original_plan_path):
    path = Path(original_plan_path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != OLD_PLAN_SHA:
        raise ValueError('The frozen original EU request plan differs')
    expected = json.loads(path.read_bytes())
    expected.update(plan_id='native-m063-20261026-ex', requests=REQUESTS,
        fixture_dependency_sha256=PINNED, fixture_correction=CORRECTION)
    expected['sources']['run_shared_trimmed_checks_ex.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if plan != expected:
        raise ValueError('EX must preserve the complete EU contract with the registered date correction')


def run(plan_path):
    plan_path = Path(plan_path); plan = json.loads(plan_path.read_bytes())
    validate_fixture_plan(plan, plan_path.with_name('shared_trimmed_m063_eu_plan.json'))
    _original.REQUESTS = deepcopy(REQUESTS)
    return _original.run(plan_path)


if __name__ == '__main__': run(sys.argv[1])
