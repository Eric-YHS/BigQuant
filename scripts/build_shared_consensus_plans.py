"""Register EG exact algorithm research and EH actual native boundary checks."""

import json
from pathlib import Path

from run_full135_research import sha
from run_shared_consensus_research import WINDOWS, CANDIDATE_SHA
from run_shared_consensus_checks import REQUESTS


ROOT = Path(__file__).resolve().parents[1]


def write(path, plan):
    data = (json.dumps(plan, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    if path.exists() and path.read_bytes() != data: raise ValueError('Registered shared plan changed: ' + str(path))
    if not path.exists(): path.write_bytes(data)
    print(str(path), sha(path))


def build():
    names = ['run_shared_consensus_research.py', 'run_shared_m055_capture.py', 'run_full135_research.py',
             'run_platform_validation.py', 'run_zr_refit_checks.py']
    sources = {name: sha(ROOT / 'scripts' / name) for name in names}
    capture = ROOT / 'configs/shared_m055_capture_ef_plan.json'
    research_path = ROOT / 'configs/shared_consensus_research_eg_plan.json'
    research = dict(plan_id='shared-consensus-research-20261026-eg', validation_kind='shared_kernel_replay',
        capture_plan=dict(file=capture.name, sha256=sha(capture)),
        capture_state='shared-m055-capture-20261026-ef.state.json', sources=sources,
        combination_helper=dict(file='consensus_blend.py', sha256=sha(ROOT / 'src/gifp_factor/consensus_blend.py')),
        candidates={identity: dict(file=identity + '.ipynb', sha256=digest) for identity, digest in CANDIDATE_SHA.items()},
        windows=WINDOWS, datasources={'bar1m': 'cpt_gifp_2026_stock_bar1m'},
        validation_role='Previously observed retrospective research through exact packaged main callbacks')
    write(research_path, research)
    checks_sources = {**sources, 'run_shared_consensus_checks.py': sha(ROOT / 'scripts/run_shared_consensus_checks.py')}
    checks = dict(plan_id='shared-consensus-checks-20261026-eh', sources=checks_sources,
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        research_plan=dict(file=research_path.name, sha256=sha(research_path)),
        research_state='shared-consensus-research-20261026-eg.state.json',
        requests=REQUESTS, absolute_tolerance=1e-7)
    write(ROOT / 'configs/shared_consensus_checks_eh_plan.json', checks)


if __name__ == '__main__': build()
