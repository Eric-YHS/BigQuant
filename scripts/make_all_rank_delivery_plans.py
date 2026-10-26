"""Freeze EP/EQ M060 delivery plans and source ZIPs after actual evidence exists."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

from run_all_rank_research import BASE_SHA, CONTROL_SHA, DK_HASHES, WINDOWS, sha


ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ID = 'all-rank-m060-20261026-ep'
NATIVE_ID = 'native-m060-20261026-eq'


def read(path): return json.loads(Path(path).read_bytes())


def freeze(path, data):
    path = Path(path)
    if path.exists() and path.read_bytes() != data:
        raise ValueError('Frozen delivery artifact differs: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists(): path.write_bytes(data)


def research_plan():
    from build_zr_full135 import notebook_code
    from build_zr_all_rank import replace_source, PARENT_SHA
    from import_zr_all_rank import import_parameters
    training_path = ROOT/'configs/zr_all_rank_training_plan.json'
    training = read(training_path)
    parameters = ROOT/'experiments'/training['plan_id']/'parameters.json'
    accepted = import_parameters(parameters, training_path)
    if accepted['status'] != 'complete': raise ValueError('Complete actual EM training before EP registration')
    notebook = ROOT/'notebooks/candidates/M060/factor.ipynb'
    code, metadata = notebook_code(notebook)
    parent = ROOT/'notebooks/candidates/M055/factor.ipynb'
    if sha(parent) != PARENT_SHA or replace_source(notebook_code(parent)[0], read(parameters)) != code:
        raise ValueError('M060 differs from the accepted actual annual GB replacement')
    if metadata['rank_parameters_sha256'] != sha(parameters) or metadata['rank_training_provenance'] != accepted['provenance']:
        raise ValueError('M060 model metadata differs from accepted EM training')
    plan = deepcopy(read(ROOT/'configs/full135_research_m048_plan.json'))
    plan.update(plan_id=RESEARCH_ID, created_at=datetime.now(timezone.utc).isoformat(), candidate='M060',
        sources={name: sha(ROOT/'scripts'/name) for name in
            ['run_all_rank_research.py', 'run_full135_research.py', 'run_platform_validation.py']},
        candidate_notebook=dict(file='M060.ipynb', sha256=sha(notebook)),
        control_factor=dict(file='full135-research-m048-20261026-dk-M036-factor.parquet', sha256=CONTROL_SHA),
        control_evidence={key: dict(file='dk_'+key+'.json', sha256=digest) for key, digest in DK_HASHES.items()},
        rank_training=dict(plan_id=training['plan_id'], parameters_sha256=sha(parameters), provenance=accepted['provenance']),
        validation_role='Previously observed retrospective 2024/2025; annual LambdaRank versus exact M036 scored input')
    return plan


def native_plan(research_plan_path, cloud_parent='..'):
    import run_all_rank_checks as checker
    from import_all_rank_research import accept
    research_plan_path = Path(research_plan_path).resolve()
    research = read(research_plan_path)
    folder = ROOT/'experiments'/research['plan_id']
    accepted = accept(folder/'state.json', research_plan_path)
    state = read(folder/'state.json')
    if accepted['status'] != 'complete': raise ValueError('Complete accepted EP research before EQ registration')
    def upstream(name): return (Path(cloud_parent)/name).as_posix()
    cache = state['factor_caches']['M060']
    plan = dict(plan_id=NATIVE_ID, created_at=datetime.now(timezone.utc).isoformat(),
        blend_kind='full135_successor', experiment='M060', script_sha256=sha(ROOT/'scripts/run_all_rank_checks.py'),
        rank_dependency_sha256=checker.RANK_DEPENDENCY_SHA256, dependency_sha256=checker.DEPENDENCY_SHA256,
        notebook='M060.ipynb', notebook_sha256=research['candidate_notebook']['sha256'],
        datasources=research['datasources'], absolute_tolerance=1e-7, requests=deepcopy(checker.REQUESTS),
        scope=dict(start=checker.SCOPE[0], end=checker.SCOPE[1], comparison_components=dict(
            start=checker.REFERENCE[0], end=checker.REFERENCE[1], factor=upstream(cache['file']), factor_sha256=cache['sha256'],
            research_plan=upstream(research_plan_path.name), research_plan_sha256=sha(research_plan_path),
            research_state=upstream(research['plan_id']+'.state.json'), research_state_sha256=sha(folder/'state.json')),
            evaluations=[dict(case_id=r['case_id'], start=r['start'], end=r['end'], expected_metrics=r['metrics'])
                for r in state['completed'] if r['case_id']=='M060-PRIMARY24_25']))
    checker.validate_plan(plan)
    return plan


def package(kind, plan_path):
    """Create exact source snapshots and a guarded, inert cloud launcher script."""
    plan_path = Path(plan_path).resolve(); plan = read(plan_path)
    files = {plan_path.name: plan_path}
    if kind == 'research':
        for name in plan['sources']: files[name] = ROOT/'scripts'/name
        for key in ['candidate_notebook', 'control_notebook', 'baseline_notebook']:
            item = plan[key]; files[item['file']] = ROOT/'notebooks/candidates'/Path(item['file']).stem/'factor.ipynb'
        old = ROOT/'experiments/full135-research-m048-20261026-dk'
        originals = dict(plan=ROOT/'configs/full135_research_m048_plan.json', state=old/'state.json', results=old/'results.json')
        for key, item in plan['control_evidence'].items(): files[item['file']] = originals[key]
        runner = 'run_all_rank_research.py'
        cloud_directory = '/home/aiuser/work/round15_models'
    else:
        names = ['run_all_rank_checks.py', 'run_full135_checks.py', 'run_zr_refit_checks.py', 'run_platform_validation.py']
        files.update({name: ROOT/'scripts'/name for name in names})
        files['M060.ipynb'] = ROOT/'notebooks/candidates/M060/factor.ipynb'
        runner = 'run_all_rank_checks.py'
        cloud_directory = '/home/aiuser/work/round15_models/native_checks_eq'
    folder = ROOT/'experiments'/plan['plan_id']/'source'
    for name, path in files.items(): freeze(folder/name, path.read_bytes())
    expected = {name: sha(path) for name, path in files.items()}
    archive = ROOT/'.local'/('m060_'+kind+'_source.zip')
    if archive.exists():
        with zipfile.ZipFile(archive) as existing:
            if set(existing.namelist()) != set(files) or any(existing.read(n) != p.read_bytes() for n, p in files.items()):
                raise ValueError('Existing private source ZIP differs')
    else:
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
            for name, path in files.items(): output.writestr(name, path.read_bytes())
    program = '\n'.join([
        'from pathlib import Path', 'import hashlib,json,os,subprocess,zipfile',
        'root=Path('+repr(cloud_directory)+')', 'root.mkdir(parents=True,exist_ok=True)',
        'expected='+repr(expected),
        "uploaded=Path('/home/aiuser/work/round12_candidates/refinement/"+archive.name+"')",
        'assert hashlib.sha256(uploaded.read_bytes()).hexdigest()=='+repr(sha(archive)),
        "marker=root/"+repr(plan['plan_id']+'.launch.json'), 'assert not marker.exists()',
        'with zipfile.ZipFile(uploaded) as z:', '    assert set(z.namelist())==set(expected)',
        '    for name,digest in expected.items():', '        data=z.read(name)',
        '        assert hashlib.sha256(data).hexdigest()==digest',
        '        assert not (root/name).exists() or (root/name).read_bytes()==data',
        '    for name in expected:', '        if not (root/name).exists():(root/name).write_bytes(z.read(name))',
        'log=open(root/'+repr(plan['plan_id']+'.log')+",'ab')",
        'p=subprocess.Popen('+repr(['python','-u',runner,plan_path.name])+",cwd=root,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))",
        'marker.write_text(json.dumps(dict(pid=p.pid,plan_id='+repr(plan['plan_id'])+')))', 'print(p.pid,flush=True)'])
    launcher = ROOT/'.local'/('launch_m060_'+kind+'.py')
    freeze(launcher, program.encode('utf-8'))
    return dict(plan_id=plan['plan_id'], plan_sha256=sha(plan_path), zip=str(archive), zip_sha256=sha(archive), launcher=str(launcher))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['research', 'native'])
    parser.add_argument('--research-plan', default=str(ROOT/'configs/all_rank_m060_ep_plan.json'))
    parser.add_argument('--cloud-parent', default='..'); parser.add_argument('--output'); parser.add_argument('--package', action='store_true')
    args = parser.parse_args()
    plan = research_plan() if args.kind=='research' else native_plan(args.research_plan, args.cloud_parent)
    output = Path(args.output or ROOT/'configs'/('all_rank_m060_ep_plan.json' if args.kind=='research' else 'native_m060_eq_plan.json'))
    if output.exists():
        prior = read(output); plan['created_at'] = prior['created_at']
    freeze(output, (json.dumps(plan, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    print(json.dumps(package(args.kind, output) if args.package else dict(path=str(output), sha256=sha(output))))
