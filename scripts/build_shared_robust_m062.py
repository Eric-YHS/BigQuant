"""Freeze optional M062 only after the actual accepted M060 model exists."""

import argparse
import json
from pathlib import Path

from build_round3_candidates import write_notebook
from build_zr_full135 import ROOT, notebook_code
from build_robust_candidate import candidate_source
from run_full135_research import sha
from shared_robust_m062 import DESIGN, WINDOWS, REQUESTS


def accepted_parent(parent, training_path, parameters_path):
    if not all(Path(p).is_file() for p in [parent, training_path, parameters_path]):
        raise ValueError('The actual M060 Notebook and accepted model artifacts must exist before freezing M062')
    text, metadata = notebook_code(parent)
    training = json.loads(Path(training_path).read_bytes())
    parameters_sha = sha(parameters_path)
    if (metadata['experiment'] != 'M060' or training['status'] != 'complete'
            or training.get('model_sha256', training.get('parameters_sha256')) != parameters_sha
            or parameters_sha not in metadata.values()):
        raise ValueError('Actual M060 Notebook metadata and accepted parameters/training differ')
    return text, dict(file='M060.ipynb', sha256=sha(parent)), dict(training_sha256=sha(training_path),
        parameters_sha256=parameters_sha, plan_id=training['plan_id'])


def freeze(path, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data: raise ValueError('Frozen M062 registration differs')
    if not path.exists(): path.write_bytes(data)
    return dict(file=path.name, sha256=sha(path))


def build(parent, training, parameters, native_plan):
    parent_text, parent_item, accepted = accepted_parent(parent, training, parameters)
    native_path = Path(native_plan); native = json.loads(native_path.read_bytes())
    if native['experiment'] != 'M060' or native['notebook_sha256'] != parent_item['sha256']:
        raise ValueError('Register the actual M060 native capture plan for the same accepted parent')
    helper = ROOT / 'src/gifp_factor/robust_opinion_blend.py'
    original = json.loads((ROOT / 'configs/shared_robust_m061_en_plan.json').read_bytes())
    if sha(helper) != original['combination_helper']['sha256']: raise ValueError('Use the exact fixed M061 robust formula')
    text = candidate_source(parent_text, helper.read_text(encoding='utf-8'))
    target = ROOT / 'notebooks/candidates/M062/factor.ipynb'
    if target.exists():
        previous, metadata = notebook_code(target)
        if previous != text or metadata['accepted_parent_training'] != accepted: raise ValueError('Frozen M062 differs')
    else:
        write_notebook('M062', '完整排序模型的稳健意见组合', text, dict(kind='actual_rank_parent_robust_opinions',
            parent_notebook_sha256=parent_item['sha256'], accepted_parent_training=accepted,
            design=DESIGN, combination_source_sha256=sha(helper), original_model_parameters_preserved=True))
    names = ['run_shared_robust_m062_research.py', 'shared_robust_m062.py', 'run_shared_robust_research.py',
        'shared_robust_m061.py', 'run_shared_m055_capture.py', 'run_shared_consensus_research.py',
        'run_full135_research.py', 'run_platform_validation.py', 'run_zr_refit_checks.py']
    sources = {name: sha(ROOT / 'scripts' / name) for name in names}
    research_path = ROOT / 'configs/shared_robust_m062_er_plan.json'
    research = dict(plan_id='shared-robust-m062-20261026-er', candidate='M062', design=DESIGN, windows=WINDOWS,
        validation_kind='shared_kernel_replay', parent_notebook=parent_item, accepted_parent_training=accepted,
        candidate_notebook=dict(file='M062.ipynb', sha256=sha(target)),
        combination_helper=dict(file='robust_opinion_blend.py', sha256=sha(helper)), sources=sources,
        datasources=native['datasources'], native_parent=dict(plan=dict(file='native_checks_eq/' + native_path.name,
            sha256=sha(native_path)), state='native_checks_eq/' + native['plan_id'] + '.state.json'))
    research_item = freeze(research_path, research); research_item['file'] = research_path.name
    checks = dict(plan_id='native-m062-20261026-es', candidate='M062',
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        sources={**sources, 'run_shared_robust_m062_checks.py': sha(ROOT / 'scripts/run_shared_robust_m062_checks.py'),
                 'run_shared_robust_checks.py': sha(ROOT / 'scripts/run_shared_robust_checks.py')},
        research_plan=research_item, research_state=research['plan_id'] + '.state.json', requests=REQUESTS, absolute_tolerance=1e-7)
    checks_item = freeze(ROOT / 'configs/shared_robust_m062_es_plan.json', checks)
    return dict(status='ready', candidate='M062', notebook_sha256=sha(target), parent_notebook_sha256=parent_item['sha256'],
                research_plan=research_item, checks_plan=checks_item)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', default=str(ROOT / 'notebooks/candidates/M060/factor.ipynb'))
    parser.add_argument('--training', default=str(ROOT / 'experiments/zr-full135-all-rank-fit-20261026-em/training.json'))
    parser.add_argument('--parameters', default=str(ROOT / 'experiments/zr-full135-all-rank-fit-20261026-em/parameters.json'))
    parser.add_argument('--native-plan', default=str(ROOT / 'configs/native_m060_eq_plan.json'))
    args = parser.parse_args(); print(json.dumps(build(args.parent, args.training, args.parameters, args.native_plan)))
