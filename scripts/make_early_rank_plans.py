"""Create frozen M059 research/native plans after their actual inputs exist."""

import argparse
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path

from train_zr_early_rank import sha
from run_early_rank_research import BASE_SHA,CONTROL_SHA,DW_HASHES,WINDOWS


ROOT=Path(__file__).resolve().parents[1]
RESEARCH_ID='early-rank-m059-20261026-ek'
NATIVE_ID='native-m059-20261026-el'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def research_plan():
    from build_zr_full135 import notebook_code
    notebook=ROOT/'notebooks/candidates/M059/factor.ipynb'
    _,metadata=notebook_code(notebook)
    training_plan=read(ROOT/'configs/zr_early_rank_training_plan.json')
    accepted=read(ROOT/'experiments'/training_plan['plan_id']/'training.json')
    if (accepted['status']!='complete' or accepted['plan_sha256']!=sha(ROOT/'configs/zr_early_rank_training_plan.json')
            or accepted['model_sha256']!=metadata['rank_parameters_sha256']
            or accepted['provenance']!=metadata['rank_training_provenance']):
        raise ValueError('Build research from the actual accepted EI model and final training plan')
    parent=read(ROOT/'configs/early_coverage_m055_plan.json')
    plan=deepcopy(parent)
    plan.update(plan_id=RESEARCH_ID,created_at=datetime.now(timezone.utc).isoformat(),candidate='M059',
        sources={name:sha(ROOT/'scripts'/name) for name in ['run_early_rank_research.py','run_early_coverage_research.py','run_full135_research.py','run_platform_validation.py']},
        candidate_notebook=dict(file='M059.ipynb',sha256=sha(notebook)),control_notebook=parent['candidate_notebook'],
        control_factor=dict(file='early-coverage-m055-20261026-dw-M055-factor.parquet',sha256=CONTROL_SHA),
        control_evidence={key:dict(file='dw_'+key+'.json',sha256=digest) for key,digest in DW_HASHES.items()},
        rank_training=dict(plan_id=training_plan['plan_id'],parameters_sha256=accepted['model_sha256'],provenance=accepted['provenance']),
        validation_role='Previously observed retrospective 2022/2023 research; mature early symmetric LambdaRank versus M055')
    plan['base_cache']['sha256']=BASE_SHA
    return plan


def native_plan(research_plan_path,cloud_parent='..'):
    import run_early_rank_checks as checker
    research_plan_path=Path(research_plan_path);research=read(research_plan_path)
    folder=ROOT/'experiments'/research['plan_id'];state=read(folder/'state.json');results=read(folder/'results.json')
    from import_early_rank_research import validate
    validate(state,research)
    if (results['status']!='complete' or results['plan_sha256']!=sha(research_plan_path)
            or results['state_sha256']!=sha(folder/'state.json') or results['completed']!=state['completed']):
        raise ValueError('Register actual accepted M059 research before native replay')
    def upstream(name):return str(Path(cloud_parent)/name).replace('\\','/')
    cache=state['factor_caches']['M059']
    plan=dict(plan_id=NATIVE_ID,created_at=datetime.now(timezone.utc).isoformat(),blend_kind='full135_successor',
        experiment='M059',script_sha256=sha(ROOT/'scripts/run_early_rank_checks.py'),
        rank_dependency_sha256=checker.RANK_DEPENDENCY_SHA256,dependency_sha256=checker.DEPENDENCY_SHA256,
        notebook='M059.ipynb',notebook_sha256=research['candidate_notebook']['sha256'],datasources=research['datasources'],
        absolute_tolerance=1e-7,requests=deepcopy(checker.REQUESTS),
        scope=dict(start=checker.SCOPE[0],end=checker.SCOPE[1],comparison_components=dict(start=checker.REFERENCE[0],end=checker.REFERENCE[1],
            factor=upstream(cache['file']),factor_sha256=cache['sha256'],research_plan=upstream(research_plan_path.name),
            research_plan_sha256=sha(research_plan_path),research_state=upstream(research['plan_id']+'.state.json'),
            research_state_sha256=sha(folder/'state.json')),
            evaluations=[dict(case_id=r['case_id'],start=r['start'],end=r['end'],expected_metrics=r['metrics'])
                for r in state['completed'] if r['experiment']=='M059' and r['case_id']=='M059-PRIMARY22_23'],
            late_control=dict(start='2024-02-01 00:00:00',end=checker.SCOPE[1],notebook='M036.ipynb',
                notebook_sha256='73b1985ad00463fdd5795b9a496ff26400744d0c7c83858f7e49857dee075757',
                factor=upstream('full135-research-m048-20261026-dk-M036-factor.parquet'),
                factor_sha256='83bddbbb59a41e0f6b204a483a563348ac014460079a31a18845982a22c808bd')))
    checker.validate_plan(plan);return plan


def write_new(path,value):
    path=Path(path);encoded=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    if path.exists():raise ValueError('A frozen plan already exists; retain it or allocate a new identifier')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(encoded);return str(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('kind',choices=['research','native'])
    parser.add_argument('--research-plan',default=str(ROOT/'configs/early_rank_m059_plan.json'))
    parser.add_argument('--cloud-parent',default='..');parser.add_argument('--output')
    args=parser.parse_args()
    result=research_plan() if args.kind=='research' else native_plan(args.research_plan,args.cloud_parent)
    output=args.output or str(ROOT/'configs'/('early_rank_m059_plan.json' if args.kind=='research' else 'native_m059_el_plan.json'))
    print(write_new(output,result))
