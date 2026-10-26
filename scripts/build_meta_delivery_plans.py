"""Register delivery only for an actual accepted and regenerated M064 Notebook."""

import argparse
import json
from pathlib import Path

from build_zr_full135 import ROOT, notebook_code
from run_full135_research import sha
from run_shared_m055_capture import PARENT_SHA
from shared_meta_m064 import WINDOWS, REQUESTS


def actual_model(parameters, training_plan, notebook):
    required = [parameters, training_plan, notebook, ROOT / 'scripts/build_meta_stack_candidate.py',
                ROOT / 'scripts/import_zr_meta_stack.py', ROOT / 'src/gifp_factor/meta_stack.py']
    if not all(Path(p).is_file() for p in required): raise ValueError('Actual accepted M064 artifacts must exist before delivery registration')
    from import_zr_meta_stack import import_parameters
    from build_meta_stack_candidate import candidate_source, source_proof
    accepted = import_parameters(parameters, training_plan)
    if accepted['status'] != 'complete': raise ValueError('Complete actual causal meta-model acceptance is required')
    parent = ROOT / 'notebooks/candidates/M055/factor.ipynb'
    if sha(parent) != PARENT_SHA: raise ValueError('Actual fixed M055 parent differs')
    parent_text = notebook_code(parent)[0]; candidate, metadata = notebook_code(notebook)
    model = json.loads(Path(parameters).read_bytes())
    helper = (ROOT / 'src/gifp_factor/meta_stack.py').read_text(encoding='utf-8')
    if (metadata['experiment'] != 'M064' or metadata['meta_parameters_sha256'] != sha(parameters)
            or metadata['parent_notebook_sha256'] != PARENT_SHA
            or metadata['meta_training_plan_id'] != model['plan_id']
            or metadata['meta_training_provenance'] != model['provenance'] or metadata['design'] != model['design']
            or metadata['combination_source_sha256'] != sha(ROOT / 'src/gifp_factor/meta_stack.py')
            or candidate != candidate_source(parent_text, model, helper)):
        raise ValueError('Actual packaged M064 differs from accepted parameters or full source regeneration')
    proof = source_proof(parent_text, candidate, model, helper)
    training = ROOT / 'experiments' / model['plan_id'] / 'training.json'
    if not training.is_file(): raise ValueError('Accepted actual meta-model training record is missing')
    return model, training, proof


def freeze(path, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data: raise ValueError('Existing immutable meta-model delivery plan differs')
    if not path.exists(): path.write_bytes(data)
    return dict(file=path.name, sha256=sha(path))


def build(parameters, training_plan, notebook):
    model, training, proof = actual_model(parameters, training_plan, notebook)
    names = ['run_shared_meta_research.py', 'shared_meta_m064.py', 'run_shared_robust_research.py',
        'shared_robust_m061.py', 'run_shared_m055_capture.py', 'run_shared_consensus_research.py',
        'run_full135_research.py', 'run_platform_validation.py', 'run_zr_refit_checks.py',
        'build_meta_stack_candidate.py', 'import_zr_meta_stack.py', 'train_zr_meta_stack.py',
        'build_round3_candidates.py', 'build_zr_full135.py', 'import_zr_refit_parameters.py']
    sources = {name: sha(ROOT / 'scripts' / name) for name in names}
    capture_path = ROOT / 'configs/shared_m055_capture_ef_plan.json'
    research = dict(plan_id='shared-meta-m064-20261026-ez', candidate='M064', windows=WINDOWS,
        validation_kind='shared_kernel_replay', parent_notebook=dict(file='M055.ipynb', sha256=PARENT_SHA),
        candidate_notebook=dict(file='M064.ipynb', sha256=sha(notebook)), source_proof=proof,
        model=dict(file='meta_stack_parameters.json', sha256=sha(parameters)),
        accepted_training=dict(file='m064_accepted_training.json', sha256=sha(training)),
        training_plan=dict(file=Path(training_plan).name, sha256=sha(training_plan)),
        combination_helper=dict(file='meta_stack.py', sha256=sha(ROOT / 'src/gifp_factor/meta_stack.py')),
        sources=sources, capture_plan=dict(file=capture_path.name, sha256=sha(capture_path)),
        capture_state='shared-m055-capture-20261026-ef.state.json', datasources={'bar1m': 'cpt_gifp_2026_stock_bar1m'})
    research_path = ROOT / 'configs/shared_meta_m064_ez_plan.json'; item = freeze(research_path, research)
    checks = dict(plan_id='native-meta-m064-20261026-fa', candidate='M064',
        validation_kind='actual_short_native_requests_plus_shared_kernel_five_year_replay',
        research_plan=item, research_state=research['plan_id'] + '.state.json', requests=REQUESTS, absolute_tolerance=1e-7,
        sources={**sources, 'run_shared_meta_checks.py': sha(ROOT / 'scripts/run_shared_meta_checks.py'),
                 'run_shared_robust_checks.py': sha(ROOT / 'scripts/run_shared_robust_checks.py')})
    check_item = freeze(ROOT / 'configs/shared_meta_m064_fa_plan.json', checks)
    return dict(status='ready', candidate='M064', notebook_sha256=sha(notebook), research_plan=item, checks_plan=check_item)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parameters', default=str(ROOT / 'experiments/zr-meta-stack-fit-20261026-ey/parameters.json'))
    parser.add_argument('--training-plan', default=str(ROOT / 'configs/zr_meta_stack_training_plan.json'))
    parser.add_argument('--notebook', default=str(ROOT / 'notebooks/candidates/M064/factor.ipynb'))
    args = parser.parse_args(); print(json.dumps(build(args.parameters, args.training_plan, args.notebook)))
