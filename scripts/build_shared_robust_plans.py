"""Preregister one fixed robust algorithm and its actual native request checks."""

import json
from pathlib import Path

from run_full135_research import sha
from shared_robust_m061 import CANDIDATE_SHA, DESIGN, WINDOWS, REQUESTS


ROOT = Path(__file__).resolve().parents[1]


def write(path, plan):
    data = (json.dumps(plan, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    if path.exists() and path.read_bytes() != data: raise ValueError('Existing robust preregistration changed')
    if not path.exists(): path.write_bytes(data)
    print(str(path), sha(path))


def build():
    names = ['run_shared_robust_research.py', 'shared_robust_m061.py', 'run_shared_m055_capture.py',
             'run_shared_consensus_research.py', 'run_full135_research.py', 'run_platform_validation.py', 'run_zr_refit_checks.py']
    sources = {name: sha(ROOT / 'scripts' / name) for name in names}
    capture_path = ROOT / 'configs/shared_m055_capture_ef_plan.json'
    research_path = ROOT / 'configs/shared_robust_m061_en_plan.json'
    plan = dict(plan_id='shared-robust-m061-20261026-en', candidate='M061', design=DESIGN,
        validation_kind='shared_kernel_replay', capture_plan=dict(file=capture_path.name, sha256=sha(capture_path)),
        capture_state='shared-m055-capture-20261026-ef.state.json',
        candidate_notebook=dict(file='M061.ipynb', sha256=CANDIDATE_SHA),
        combination_helper=dict(file='robust_opinion_blend.py', sha256=sha(ROOT / 'src/gifp_factor/robust_opinion_blend.py')),
        sources=sources, windows=WINDOWS, datasources={'bar1m': 'cpt_gifp_2026_stock_bar1m'}, early_primary=None,
        validation_role='Retrospective paired comparison through exact packaged main and common validated market kernels')
    write(research_path, plan)
    checks = dict(plan_id='native-m061-20261026-eo', candidate='M061',
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        sources={**sources, 'run_shared_robust_checks.py': sha(ROOT / 'scripts/run_shared_robust_checks.py')},
        research_plan=dict(file=research_path.name, sha256=sha(research_path)),
        research_state='shared-robust-m061-20261026-en.state.json', requests=REQUESTS, absolute_tolerance=1e-7)
    write(ROOT / 'configs/shared_robust_m061_eo_plan.json', checks)


if __name__ == '__main__': build()
