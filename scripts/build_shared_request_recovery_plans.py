"""Freeze EV/EW recovery plans with the existing full research and source gates."""

import json
from pathlib import Path

from run_full135_research import sha
from shared_request_recovery import recovered_requests

ROOT = Path(__file__).resolve().parents[1]


def build():
    for old_name, new_name, identity, runner in [
        ('shared_consensus_checks_eh_plan.json', 'shared_consensus_checks_ev_plan.json',
         'shared-consensus-checks-20261026-ev', 'run_shared_consensus_checks_ev.py'),
        ('shared_robust_m061_eo_plan.json', 'shared_robust_m061_ew_plan.json',
         'native-m061-20261026-ew', 'run_shared_robust_checks_ew.py')]:
        old_path = ROOT / 'configs' / old_name
        plan = json.loads(old_path.read_bytes())
        plan['plan_id'] = identity; plan['requests'] = recovered_requests(plan['requests'])
        plan['sources'].update({name: sha(ROOT / 'scripts' / name) for name in [runner, 'shared_request_recovery.py']})
        plan['boundary_recovery'] = dict(original_plan_sha256=sha(old_path), original_plan_id=json.loads(old_path.read_bytes())['plan_id'],
            reason='The original early prefix falls entirely inside the 2022 Spring Festival exchange closure')
        path = ROOT / 'configs' / new_name
        data = (json.dumps(plan, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
        if path.exists() and path.read_bytes() != data: raise ValueError('Frozen request recovery plan differs')
        if not path.exists(): path.write_bytes(data)
        print(str(path), sha(path))


if __name__ == '__main__': build()
