"""Validate M047 research and reuse independently checked CH control results."""

import ast
import hashlib
import importlib.util
from pathlib import Path

DEPENDENCY_SHA256={'import_zr_refit_research.py':'7f80885498365f5feba5b8c2d094428623e8488c34d91f1f165d6f5f778380e0'}
BASE_RESEARCH_SHA256='938571dbd66251adfda544cbfb7e373f221e53e61e2f608624d62adab501eb26'
_path=Path(__file__).with_name('import_zr_refit_research.py')
_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!=DEPENDENCY_SHA256[_path.name]:
    raise ValueError('Frozen research-import dependency changed')
_tree=ast.parse(_raw.decode('utf-8'))
_guards=[node for node in _tree.body if isinstance(node,ast.If) and isinstance(node.test,ast.Compare)
         and isinstance(node.test.left,ast.Name) and node.test.left.id=='__name__']
if len(_guards)!=1:
    raise ValueError('Review research-import CLI boundary')
_tree.body.remove(_guards[0])
_replacements={'run_zr_refit_research.py':'run_zr_refit_research.py',
               'docs/ROUND13_REFIT_RESULTS.md':'docs/ROUND14_DART_RESULTS.md'}
_found={key:0 for key in _replacements}
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Constant) and isinstance(_node.value,str) and _node.value in _replacements:
        _found[_node.value]+=1
        _node.value=_replacements[_node.value]
if _found!={'run_zr_refit_research.py':2,'docs/ROUND13_REFIT_RESULTS.md':1}:
    raise ValueError('Review fixed M047 research-import adaptation')
ast.fix_missing_locations(_tree)
DERIVED_AST_SHA256=hashlib.sha256(ast.dump(_tree,include_attributes=False).encode()).hexdigest()
exec(compile(_tree,str(_path),'exec'),globals())
_verify_own_state=verify_state
_import_own_state=import_state
_control_spec=importlib.util.spec_from_file_location('frozen_ch_control_importer',_path)
_control_importer=importlib.util.module_from_spec(_control_spec)
_control_spec.loader.exec_module(_control_importer)


def verify_registration(plan,plan_path,root):
    folder=root/'experiments'/plan['plan_id']/'source'
    frozen_file(folder,Path(plan_path).name,sha(plan_path))
    runner=frozen_file(folder,'run_zr_refit_research.py',plan['script_sha256'])
    if sha(root/'scripts'/runner.name)!=plan['script_sha256'] or plan['script_sha256']!=BASE_RESEARCH_SHA256:
        raise ValueError('Market research runner differs from its registered snapshot')
    if (plan['variants']!=['M047'] or plan['candidates']!=['M047']
            or plan['component_entry']!='M047' or set(plan['notebooks'])!={'M008','M036','M047'}
            or set(plan['parameters'])!={'M047'}):
        raise ValueError('Register M047 with the two frozen source Notebooks and one learned model')
    dependencies=plan.get('dependency_sha256',{})
    required={'run_zr_refit_research.py','run_platform_validation.py',
              'train_zr_dart.py','build_zr_dart.py','import_zr_dart.py',
              'zr_refit_research_plan.json'}
    if not required.issubset(dependencies) or dependencies.get('run_zr_refit_research.py')!=BASE_RESEARCH_SHA256:
        raise ValueError('Market research requires the exact frozen CH research dependency')
    for name,value in dependencies.items():
        if Path(name).name!=name:
            raise ValueError('Use flat registered research dependencies')
        frozen_file(folder,name,value)
        local=root/'configs'/name if name=='zr_refit_research_plan.json' else root/'scripts'/name
        if sha(local)!=value:
            raise ValueError('Research dependency differs from current registered source')
    helper=folder/'run_platform_validation.py'
    if sha(helper)!=sha(root/'scripts'/helper.name):
        raise ValueError('Market research helper differs from frozen source')
    for identity,item in plan['notebooks'].items():
        frozen_file(folder,item['file'],item['sha256'])
        if sha(root/f'notebooks/candidates/{identity}/factor.ipynb')!=item['sha256']:
            raise ValueError('Market research Notebook differs from registered bytes')
    item=plan['parameters']['M047']
    model=read(frozen_file(folder,item['file'],item['sha256']))
    accepted=root/'experiments'/model['plan_id']
    evidence=read(accepted/'training.json')
    if (model['status']!='complete' or evidence['status']!='complete'
            or sha(accepted/'parameters.json')!=item['sha256'] or evidence['model_sha256']!=item['sha256']
            or evidence['plan_sha256']!=model['provenance']['plan_sha256']
            or evidence.get('importer_sha256')!=sha(root/'scripts/import_zr_dart.py')
            or evidence.get('feature_count')!=73
            or model['params'].get('objective')!='regression' or model['params'].get('boosting_type')!='dart'
            or model['params'].get('drop_seed')!=7 or model['params'].get('drop_rate')!=.1
            or model['params'].get('skip_drop')!=.5 or model['params'].get('max_drop')!=50
            or model['params'].get('uniform_drop') is not False):
        raise ValueError('M047 requires an independently accepted learned-parameter artifact')
    windows={window['id']:window for window in plan['windows']}
    if len(windows)!=5 or set(windows)!={'PRIMARY24_25','H2024_1','H2024_2','H2025_1','H2025_2'}:
        raise ValueError('Register the primary and four half-year M047 evaluations')
    a,b=bounds(plan['calculation_window'])
    for window in windows.values():
        first,last=bounds(window)
        if not a<=first<=last<=b or window['role']!='previously_observed_research_period':
            raise ValueError('Market research dates or roles differ')
    if bounds(windows['PRIMARY24_25'])!=tuple(map(datetime.fromisoformat,PRIMARY)):
        raise ValueError('Use the registered 2024-2025 primary interval')
    return folder,windows


def verify_controls(plan,root):
    reference=plan['control_reference']
    if (set(reference)!={'plan_id','plan_sha256','candidates'}
            or reference['plan_id']!='zr-refit-models-20261025-ch'
            or reference['candidates']!=['M041','M008','M036']):
        raise ValueError('Register the three fixed CH controls')
    control_plan_path=root/'configs/zr_refit_research_plan.json'
    control_plan=read(control_plan_path)
    if sha(control_plan_path)!=reference['plan_sha256'] or control_plan['plan_id']!=reference['plan_id']:
        raise ValueError('CH control plan fingerprint differs')
    frozen_file(root/'experiments'/plan['plan_id']/'source',control_plan_path.name,reference['plan_sha256'])
    if (control_plan['windows']!=plan['windows']
            or control_plan['calculation_window']!=plan['calculation_window']
            or any(control_plan['notebooks'][identity]['sha256']!=plan['notebooks'][identity]['sha256']
                   for identity in ('M008','M036'))
            or any(control_plan[key]['sha256']!=plan[key]['sha256'] for key in ('baseline_cache','full_cache'))):
        raise ValueError('CH controls differ in interval, baseline or full-v3 source')
    results_path=root/'experiments'/reference['plan_id']/'results.json'
    if not results_path.is_file():
        return None
    controls=read(results_path)
    checked=_control_importer.verify_state(controls,control_plan,control_plan_path,root=root)
    if checked['status']!='complete':
        return None
    if len(checked['completed'])!=30 or len(control_plan['candidates'])!=6 or len(control_plan['windows'])!=5:
        raise ValueError('Complete all thirty registered CH control evaluations')
    records=[case for case in checked['completed'] if case['experiment'] in reference['candidates']]
    if len(records)!=15:
        raise ValueError('The three CH controls require fifteen completed comparisons')
    return dict(plan_id=reference['plan_id'],plan_sha256=reference['plan_sha256'],
        results_sha256=sha(results_path),completed=records)


def verify_state(state,plan,plan_path,root=None):
    root=ROOT if root is None else Path(root)
    own=dict(state)
    own['status']=state.get('own_status',state['status'])
    public=_verify_own_state(own,plan,plan_path,root=root)
    controls=verify_controls(plan,root)
    public['own_status']=own['status']
    public['control_reference']=dict(plan['control_reference'])
    public['controls_pending']=controls is None
    public['control_completed']=[] if controls is None else controls['completed']
    if controls is None and own['status']=='complete':
        public['status']='running'
    if controls is not None:
        public['control_results_sha256']=controls['results_sha256']
    for key in ('control_reference','control_completed','control_results_sha256'):
        if key=='control_completed' and state.get('controls_pending') is True and not state.get(key):
            continue
        if key in state and state[key]!=public.get(key):
            raise ValueError('Previously imported control evidence differs from verified CH results')
    return public


def build_report(public,plan):
    records={case['case_id']:case for case in public['completed']+public['control_completed']}
    lines=['# 第十四轮丢弃树提升比较','',
        'M047 使用丢弃树提升算法；M041、M008、M036 复用同区间 CH 官方模块评测。'
        '这些指标属于复用研究区间，正式综合分由比赛提交评测生成。','',
        '状态：`'+public['status']+'`；控制评测：'+('等待完成' if public['controls_pending'] else '完整三十项已核对')+'。','']
    for window in plan['windows']:
        lines+=['## '+window['id'],'','| 候选 | IC | ICIR | 夏普 | 换手 | 最大回撤 |',
                '| --- | ---: | ---: | ---: | ---: | ---: |']
        for identity in ('M047','M041','M008','M036'):
            case=records.get(identity+'-'+window['id'])
            if case:
                lines.append('| '+identity+' | '+' | '.join(f"{case['metrics'][key]:.6f}" for key in METRICS)+' |')
        lines.append('')
    return '\n'.join(lines)


def import_state(state_path,plan_path=None,report=False):
    public=_import_own_state(state_path,plan_path,report)
    if not public['controls_pending']:
        source=ROOT/'experiments'/public['control_reference']['plan_id']/'results.json'
        target=ROOT/'experiments'/public['plan_id']/'control_evidence'/(public['control_reference']['plan_id']+'-results.json')
        if target.exists() and sha(target)!=public['control_results_sha256']:
            raise ValueError('Frozen completed CH control evidence differs')
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            target.write_bytes(source.read_bytes())
    return public


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state')
    parser.add_argument('--plan')
    parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    import_state(args.state,args.plan,args.report)
