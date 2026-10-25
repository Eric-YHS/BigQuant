"""Import learned models without accepting row arrays or causal-lineage drift."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('zr_refit_import_under_test', ROOT/'scripts/import_zr_refit_parameters.py')
imp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)
FEATURES = ['feature_'+str(i) for i in range(73)]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, 'ROOT', tmp_path)
    (tmp_path/'scripts').mkdir()
    write_json(tmp_path/'team_factors/zr_v2_linear_gbdt/factor.ipynb', dict(cells=[dict(
        cell_type='code', source='def main():\n    FEATURES = '+repr(FEATURES)+'\n')]))
    return tmp_path


def fixture_model(root, fragment=False):
    plan_id = 'test-fragment' if fragment else 'test-baseline'
    trainer = 'fragment.py' if fragment else 'train_baseline.py'
    (root/'scripts'/trainer).write_text('# frozen trainer\n', encoding='utf-8')
    folder = root/'experiments'/plan_id/'source'
    folder.mkdir(parents=True)
    (folder/trainer).write_bytes((root/'scripts'/trainer).read_bytes())
    dependency = folder/'dependency.py'
    dependency.write_text('# dependency\n', encoding='utf-8')
    sources = {'features': dict(path=dependency.name, sha256=imp.sha256(dependency))}
    if fragment:
        sources['baseline_trainer'] = dict(sources['features'])
    plan = dict(plan_id=plan_id, script_sha256=imp.sha256(folder/trainer),
                sources=sources, start='2021-01-01', end='2025-12-31',
                datasources={'bar1m':'authorized', 'exposure':'cpt_gifp_2026_exposure'}, num_threads=4)
    plan_path = write_json(root/'configs'/(plan_id+'.json'), plan)
    write_json(folder/plan_path.name, plan)
    names = FEATURES+(['frag_l5'] if fragment else [])
    provenance = dict(plan_sha256=imp.sha256(plan_path), script_sha256=plan['script_sha256'], sources=sources,
        features=names, target='next market day same exact slot close*adjust_factor',
        label_endpoint_condition='origin < seal_Jan1 and endpoint < seal_Jan1',
        activation='seal_year_February_1', exposure_table='cpt_gifp_2026_exposure',
        exposure_lag_market_days=2, original_v2_exposure_lag_market_days=1,
        missing_risk_policy='drop rows lacking dated complete risk controls',
        target_standardization='original target float32 boundary; both residual normalization passes clipped at 3',
        feature_list_selection=('frozen original73 plus predefined frag_l5; no data-availability selection'
                                if fragment else 'frozen original73 a priori; no data-availability selection'),
        early_dates='no model before first 2024-02-01; caller supplies frozen causal fallback')
    if fragment:
        provenance['feature_formula'] = imp.FEATURE_FORMULA
    tree = dict(feat=[0], thr=[.5], left=[-1], right=[-2], leaf=[-.1,.1])
    seals = [dict(seal=year, cutoff=f'{year}-01-01T00:00:00', available_from=f'{year}-02-01T00:00:00',
                  latest_origin=f'{year-1}-12-27T15:00:00', latest_endpoint=f'{year-1}-12-28T15:00:00',
                  latest_risk_source=f'{year-1}-12-25T00:00:00', training_rows=16*(i+1),
                  slot_training_rows=[i+1]*16, linear={name:[.1]*16 for name in names},
                  trees=[deepcopy(tree) for _ in range(120)], tree_export_max_absolute_difference=1e-10)
             for i, year in enumerate(imp.SEALS)]
    model = dict(plan_id=plan_id,status='complete',provenance=provenance, features=names, seals=seals,
                 params=dict(imp.BASE_PARAMS,num_threads=4),num_boost_round=120,linear_ridge=50.,
                 component_weights={'lin':1.,'gb':1.})
    if fragment:
        model['feature_validity'] = [dict(feature='frag_l5',month=f'{year}{month:02d}',
            present_rows=100, finite_rows=90, finite_rate=.9,training_rows=80,training_feature_finite_rows=70)
            for year in range(2021,2026) for month in range(1,13)]
    return model, plan_path, trainer


def import_fixture(root, model, plan_path, trainer, **kwargs):
    exported = write_json(root/'incoming.json', model)
    return imp.import_parameters(exported,plan_path,trainer_name=trainer,**kwargs)


def test_complete_73_feature_export_is_copied_byte_for_byte_and_idempotent(project):
    model, plan_path, trainer = fixture_model(project)
    summary = import_fixture(project,model,plan_path,trainer)
    output = project/'experiments'/model['plan_id']
    assert (output/'parameters.json').read_bytes() == (project/'incoming.json').read_bytes()
    assert summary['feature_count'] == 73
    assert [row['tree_count'] for row in summary['seals']] == [120]*3
    assert imp.import_parameters(project/'incoming.json',trainer_name=trainer) == summary


@pytest.mark.parametrize('change', [
    lambda m: m.update(status='training'),
    lambda m: m.update(training_arrays=[1,2]),
    lambda m: m.update(num_boost_round=121),
    lambda m: m.update(features=list(reversed(m['features']))),
    lambda m: m['params'].update(objective='huber'),
    lambda m: m['provenance'].update(exposure_lag_market_days=1),
    lambda m: m['provenance'].update(target_standardization='unclipped target'),
    lambda m: m['provenance'].update(script_sha256='0'*64),
    lambda m: m['seals'].pop(),
    lambda m: m['seals'].reverse(),
    lambda m: m['seals'][0].update(available_from='2024-01-01'),
    lambda m: m['seals'][0].update(latest_endpoint='2024-01-01'),
    lambda m: m['seals'][0].update(latest_origin='2023-12-29'),
    lambda m: m['seals'][0].update(latest_risk_source='2023-12-27'),
    lambda m: m['seals'][0].update(latest_endpoint='2023-12-28T15:00:00+08:00'),
    lambda m: m['seals'][0].update(training_rows=True),
    lambda m: m['seals'][0].update(slot_training_rows=[1]*15),
    lambda m: m['seals'][0].update(slot_training_rows=[2]*16),
    lambda m: m['seals'][0]['linear']['feature_0'].pop(),
    lambda m: m['seals'][0]['linear']['feature_0'].__setitem__(0,float('nan')),
    lambda m: m['seals'][0]['trees'].pop(),
    lambda m: m['seals'][0].update(tree_export_max_absolute_difference=1e-7),
    lambda m: m['seals'][0].update(tree_export_max_absolute_difference=float('inf')),
    lambda m: m['seals'][0].update(raw_training_rows=[]),
])
def test_refuses_causal_schema_parameter_or_evidence_drift(project, change):
    model, plan_path, trainer = fixture_model(project)
    change(model)
    with pytest.raises(ValueError):
        import_fixture(project,model,plan_path,trainer)
    assert not (project/'experiments'/model['plan_id']/'parameters.json').exists()


@pytest.mark.parametrize('tree', [
    dict(feat=[0],thr=[.5],left=[0],right=[-2],leaf=[0.,1.]),
    dict(feat=[0],thr=[.5],left=[-1],right=[-1],leaf=[0.,1.]),
    dict(feat=[0],thr=[.5],left=[-1],right=[-3],leaf=[0.,1.]),
    dict(feat=[0,0],thr=[.5,.6],left=[-1,-2],right=[-2,-3],leaf=[0.,1.,2.]),
    dict(feat=[74],thr=[.5],left=[-1],right=[-2],leaf=[0.,1.]),
    dict(feat=[True],thr=[.5],left=[-1],right=[-2],leaf=[0.,1.]),
    dict(feat=[0],thr=[float('inf')],left=[-1],right=[-2],leaf=[0.,1.]),
    dict(feat=[0],thr=[.5],left=[-1],right=[-2],leaf=[0.,False]),
    dict(feat=[0],thr=[],left=[-1],right=[-2],leaf=[0.,1.]),
])
def test_rejects_tree_cycles_shared_unreachable_or_invalid_nodes(tree):
    with pytest.raises(ValueError):
        imp.verify_tree(tree,73)


def test_slot_feature_and_constant_tree_are_valid():
    imp.verify_tree(dict(feat=[73],thr=[7.],left=[-1],right=[-2],leaf=[0.,1.]),73)
    imp.verify_tree(dict(feat=[],thr=[],left=[],right=[],leaf=[.1]),73)


@pytest.mark.parametrize('target', ['trainer','dependency','plan'])
def test_source_snapshots_must_match_registered_hashes(project,target):
    model, plan_path, trainer = fixture_model(project)
    folder = project/'experiments'/model['plan_id']/'source'
    path = {'trainer':folder/trainer,'dependency':folder/'dependency.py','plan':folder/plan_path.name}[target]
    path.write_text(path.read_text(encoding='utf-8')+'\n',encoding='utf-8')
    with pytest.raises(ValueError):
        import_fixture(project,model,plan_path,trainer)


def test_frozen_model_cannot_be_overwritten(project):
    model, plan_path, trainer = fixture_model(project)
    import_fixture(project,model,plan_path,trainer)
    model['seals'][0]['linear']['feature_0'][0] = .2
    with pytest.raises(ValueError,match='Existing frozen'):
        import_fixture(project,model,plan_path,trainer)


def test_fragment_requires_explicit_74_feature_manifest_and_monthly_availability(project):
    model, plan_path, trainer = fixture_model(project,fragment=True)
    with pytest.raises(ValueError,match='explicit feature manifest'):
        import_fixture(project,model,plan_path,trainer)
    manifest = write_json(project/'manifest.json',dict(plan_id=model['plan_id'],
        features=FEATURES+['frag_l5'],feature_formula=imp.FEATURE_FORMULA))
    summary = import_fixture(project,model,plan_path,trainer,feature_manifest=manifest)
    assert summary['feature_count'] == 74
    assert len(summary['feature_validity']) == 60
    assert summary['feature_manifest_sha256'] == imp.sha256(manifest)


@pytest.mark.parametrize('change',[
    lambda rows: rows.pop(),
    lambda rows: rows.reverse(),
    lambda rows: rows[0].update(finite_rate=.91),
    lambda rows: rows[0].update(finite_rows=101),
    lambda rows: rows[0].update(training_feature_finite_rows=81),
    lambda rows: rows[0].update(raw_rows=[]),
])
def test_fragment_monthly_audit_rejects_missing_or_inconsistent_evidence(change):
    rows = [dict(feature='frag_l5',month=f'{year}{month:02d}',present_rows=100,
        finite_rows=90,finite_rate=.9,training_rows=80,training_feature_finite_rows=70)
        for year in range(2021,2026) for month in range(1,13)]
    change(rows)
    with pytest.raises(ValueError):
        imp.validate_feature_validity(rows)


def huber_fixture(root,ranking=False):
    baseline, baseline_plan, baseline_trainer = fixture_model(root)
    if ranking:
        for i,entry in enumerate(baseline['seals']):
            entry.update(training_rows=960*(i+1),slot_training_rows=[60*(i+1)]*16)
    import_fixture(root,baseline,baseline_plan,baseline_trainer)
    baseline_path = root/'experiments'/baseline['plan_id']/'parameters.json'
    plan_id = 'test-rank' if ranking else 'test-huber'
    trainer = 'train_rank.py' if ranking else 'train_huber.py'
    (root/'scripts'/trainer).write_text('# Huber trainer\n',encoding='utf-8')
    folder = root/'experiments'/plan_id/'source'
    folder.mkdir(parents=True)
    (folder/trainer).write_bytes((root/'scripts'/trainer).read_bytes())
    (folder/baseline_trainer).write_bytes((root/'scripts'/baseline_trainer).read_bytes())
    cache_hashes = {name:hashlib.sha256(name.encode()).hexdigest() for name in ('x','y','origins','endpoints','risk_dates')}
    manifest_hash = hashlib.sha256((json.dumps(baseline['provenance'],indent=2,ensure_ascii=False)+'\n').encode()).hexdigest()
    plan = dict(plan_id=plan_id,script_sha256=imp.sha256(folder/trainer),
        baseline_model=dict(path='baseline.json',sha256=imp.sha256(baseline_path)),
        baseline_trainer=dict(path=baseline_trainer,sha256=imp.sha256(folder/baseline_trainer)),
        cache_sha256=cache_hashes,cache_manifest_sha256=manifest_hash,num_threads=4)
    plan_path = write_json(root/'configs'/(plan_id+'.json'),plan)
    write_json(folder/plan_path.name,plan)
    model = deepcopy(baseline)
    model['plan_id'] = plan_id
    model['params'].update(objective='huber',alpha=.9)
    model['provenance'] = dict(plan_sha256=imp.sha256(plan_path),script_sha256=plan['script_sha256'],
        baseline_model_sha256=imp.sha256(baseline_path),baseline_trainer_sha256=plan['baseline_trainer']['sha256'],
        causal_training=baseline['provenance'],cache_sha256=cache_hashes,cache_manifest_sha256=manifest_hash,
        algorithm_change={'objective':'huber','alpha':.9},linear_component='copied unchanged from causal baseline',
        parameter_reference='https://lightgbm.readthedocs.io/en/stable/Parameters.html#alpha')
    if ranking:
        model['params'].pop('alpha')
        model['params']['objective']='rank_xendcg'
        model['provenance'].update(algorithm_change={'objective':'rank_xendcg'},
            parameter_reference='https://lightgbm.readthedocs.io/en/stable/Parameters.html#objective',
            group_reference='https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Dataset.html',
            ranking_label='floor(7*(average_rank(y)-0.5)/group_size), clipped to 0..6',
            relevance_levels=7,group_key='feature origin timestamp',minimum_group_size=30)
        for entry in model['seals']:
            rows=entry['training_rows']
            entry['ranking_audit']=dict(training_rows=rows,group_count=rows//30,
                min_group_size=30,max_group_size=30,dropped_rows=0,dropped_groups=0,tied_groups=0,
                relevance_counts=[rows//7+int(i<rows%7) for i in range(7)],relevance_levels=7,minimum_group_size=30)
    return model,plan_path,trainer,baseline_path


def test_huber_accepts_same_fixed_cache_and_unchanged_linear_component(project):
    model,plan,trainer,baseline = huber_fixture(project)
    summary = import_fixture(project,model,plan,trainer,baseline_path=baseline)
    assert summary['params']['objective'] == 'huber'
    assert summary['provenance']['baseline_model_sha256'] == imp.sha256(baseline)


@pytest.mark.parametrize('change',[
    lambda m: m['seals'][0]['linear']['feature_0'].__setitem__(0,.2),
    lambda m: m['provenance']['cache_sha256'].update(x='0'*64),
    lambda m: m['provenance'].update(cache_manifest_sha256='0'*64),
    lambda m: m['provenance'].update(baseline_model_sha256='0'*64),
    lambda m: m['provenance']['causal_training'].update(exposure_lag_market_days=1),
    lambda m: m['provenance']['algorithm_change'].update(alpha=.8),
    lambda m: m['seals'][0].update(training_rows=32,slot_training_rows=[2]*16),
])
def test_huber_refuses_cache_lineage_linear_or_sample_changes(project,change):
    model,plan,trainer,baseline = huber_fixture(project)
    change(model)
    with pytest.raises(ValueError):
        import_fixture(project,model,plan,trainer,baseline_path=baseline)


def test_huber_revalidates_the_original_baseline_plan_snapshot(project):
    model,plan,trainer,baseline = huber_fixture(project)
    frozen = project/'experiments/test-baseline/source/test-baseline.json'
    frozen.write_text(frozen.read_text(encoding='utf-8')+'\n',encoding='utf-8')
    with pytest.raises(ValueError,match='baseline plan differs'):
        import_fixture(project,model,plan,trainer,baseline_path=baseline)


def test_rank_variant_accepts_seven_level_group_audits_and_frozen_baseline(project):
    model,plan,trainer,baseline=huber_fixture(project,ranking=True)
    summary=import_fixture(project,model,plan,trainer,baseline_path=baseline)
    assert summary['params']['objective']=='rank_xendcg'
    assert all(entry['ranking_audit']['minimum_group_size']==30 for entry in summary['seals'])


@pytest.mark.parametrize('change',[
    lambda m:m['provenance'].update(group_key='instrument'),
    lambda m:m['provenance'].update(relevance_levels=5),
    lambda m:m['provenance'].update(minimum_group_size=20),
    lambda m:m['provenance'].update(ranking_label='global future ranks'),
    lambda m:m['provenance']['algorithm_change'].update(alpha=.9),
    lambda m:m['seals'][0].pop('ranking_audit'),
    lambda m:m['seals'][0]['ranking_audit'].update(relevance_levels=8),
    lambda m:m['seals'][0]['ranking_audit'].update(min_group_size=29),
    lambda m:m['seals'][0]['ranking_audit'].update(training_rows=959),
    lambda m:m['seals'][0]['ranking_audit'].update(group_count=33),
    lambda m:m['seals'][0]['ranking_audit'].update(tied_groups=33),
    lambda m:m['seals'][0]['ranking_audit'].update(dropped_groups=1,dropped_rows=0),
    lambda m:m['seals'][0]['ranking_audit'].update(dropped_groups=1,dropped_rows=30,training_rows=930),
    lambda m:m['seals'][0]['ranking_audit'].update(relevance_counts=[960]),
    lambda m:m['seals'][0]['ranking_audit']['relevance_counts'].__setitem__(0,0),
    lambda m:m['seals'][0]['ranking_audit'].update(raw_group_rows=[]),
])
def test_rank_variant_rejects_group_label_drop_or_count_drift(project,change):
    model,plan,trainer,baseline=huber_fixture(project,ranking=True)
    change(model)
    with pytest.raises(ValueError):
        import_fixture(project,model,plan,trainer,baseline_path=baseline)


def test_rank_audit_accepts_consistent_excluded_small_group_counts():
    audit=dict(training_rows=960,group_count=32,min_group_size=30,max_group_size=30,
        dropped_groups=2,dropped_rows=35,tied_groups=32,relevance_counts=[0,0,0,960,0,0,0],
        relevance_levels=7,minimum_group_size=30)
    imp.validate_ranking_audit(audit,995)
