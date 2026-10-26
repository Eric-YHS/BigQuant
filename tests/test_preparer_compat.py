"""The compatibility bridge reproduces cloud proofs without changing source or gates."""

import ast
import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from run_preparer_compat import legacy_ast_serialization


@pytest.mark.parametrize('file,function,digest', [
    ('robust_opinion_blend.py','robust_opinion_blend','b144350a96fd999897d45be39c6a5691922f646b9ba64bc2d9a25a51cd184eb2'),
    ('consensus_blend.py','consensus_blend','f7aa2cd0a113dcffab89ed1ca553c11b5c8496ecc2be8d926ac00e6b76cf3c36')])
def test_same_frozen_helper_reproduces_actual_cloud_ast_hash(file,function,digest):
    path=ROOT/'src/gifp_factor'/file;source=path.read_bytes()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==function)
    original_dump=ast.dump;before=original_dump(node,include_attributes=True)
    with legacy_ast_serialization():
        assert hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()==digest
        with legacy_ast_serialization():
            assert hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()==digest
    assert ast.dump is original_dump
    assert original_dump(node,include_attributes=True)==before and path.read_bytes()==source


def test_real_type_parameters_are_rejected_and_context_restores_after_error():
    node=ast.parse('def synthetic():\n    return 3\n').body[0]
    if 'type_params' not in node._fields:node._fields=(*node._fields,'type_params')
    node.type_params=[ast.Name(id='T',ctx=ast.Load())]
    original=ast.dump
    with pytest.raises(ValueError,match='type_params'):
        with legacy_ast_serialization():ast.dump(node)
    assert ast.dump is original and node.type_params


def test_tampered_helper_still_fails_exact_source_proof():
    from shared_robust_m061 import source_proof
    from run_full135_research import source
    parent=source(ROOT/'notebooks/candidates/M055/factor.ipynb')
    candidate=source(ROOT/'notebooks/candidates/M061/factor.ipynb')
    helper=(ROOT/'src/gifp_factor/robust_opinion_blend.py').read_text(encoding='utf-8')
    with legacy_ast_serialization():
        assert source_proof(parent,candidate,helper)['combination_function_ast_sha256']=='b144350a96fd999897d45be39c6a5691922f646b9ba64bc2d9a25a51cd184eb2'
        with pytest.raises(ValueError,match='changed'):
            source_proof(parent,candidate,helper.replace('np.median(', 'np.mean('))
