"""Full-model replacement preserves the frozen SQL, availability and assembler."""

import ast
import base64
import importlib.util
import json
from pathlib import Path
import zlib
import pytest

ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture(autouse=True)
def script_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))

def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def test_model_replacement_preserves_every_nonmodel_entrypoint_boundary():
    builder=load('full135_builder_contract','build_zr_full135.py')
    source,_=builder.notebook_code(ROOT/'notebooks/candidates/M036/factor.ipynb')
    features=builder.parent_features(source)
    tree=dict(feat=[0],thr=[.5],left=[-1],right=[-2],leaf=[-.25,.75])
    model=dict(features=features,seals=[dict(seal=year,linear={name:[.001]*16 for name in features},
        trees={head:[tree]*120 for head in ('gb','clf5','clf12','clf25')}) for year in [2024,2025,2026]])
    audit_source=(ROOT/'scripts/audit_tree_feature_availability.py').read_text(encoding='utf-8')
    audit_tree=ast.parse(audit_source)
    normalizer=next(node for node in audit_tree.body if isinstance(node,ast.FunctionDef) and node.name=='normalize_training_storage')
    keep=next(node for node in audit_tree.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='KEEP64')
    namespace={};exec(compile(ast.Module(body=[keep],type_ignores=[]),'constants','exec'),namespace)
    changed=builder.replace_model_source(source,model,ast.get_source_segment(audit_source,normalizer),sorted(namespace['KEEP64']))
    marker='\n\n_base_main = main\n\n'
    assert source.split(marker)[0]==changed.split(marker)[0]
    old,new=ast.parse(source),ast.parse(changed)
    old_entry=next(node for node in old.body if isinstance(node,ast.FunctionDef) and node.name=='tree_components_main')
    new_entry=next(node for node in new.body if isinstance(node,ast.FunctionDef) and node.name=='tree_components_main')
    for name in ('FEATURES','SLOT_SQL','SEALS','LOOKBACK_DAYS','COMPONENTS','BOOK_WEIGHT'):
        value=lambda entry:next(node for node in entry.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id==name)
        assert ast.dump(value(old_entry),include_attributes=False)==ast.dump(value(new_entry),include_attributes=False)
    top=lambda module:{node.name:ast.dump(node,include_attributes=False) for node in module.body if isinstance(node,ast.FunctionDef) and node.name!='tree_components_main'}
    assert top(old)==top(new)
    for name in ('LINEAR','GBDT'):
        assignment=next(node for node in new_entry.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id==name)
        values=ast.literal_eval(assignment.value)
        assert len(values)==(3 if name=='LINEAR' else 12)
        if name=='GBDT':
            exported=json.loads(zlib.decompress(base64.b64decode(values[2024,'clf5'])))
            assert len(exported)==120 and exported[0]==[[0],[.5],[-1],[-2],[-.25,.75]]
    assert 'dtype=np.float32' in changed
    assert 'normalize_full135_storage(P.S)' in changed


def test_importer_waits_for_real_complete_parameters(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    importer=load('full135_import_contract','import_zr_full135.py')
    result=importer.import_parameters(tmp_path/'absent.json',tmp_path/'absent-plan.json')
    assert result['status']=='waiting'


def test_importer_refuses_unregistered_training_contract(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    importer=load('full135_import_provenance_contract','import_zr_full135.py')
    with pytest.raises(ValueError,match='complete fixed'):
        importer.verify_provenance({},dict(num_threads=2),tmp_path/'fake.json')
