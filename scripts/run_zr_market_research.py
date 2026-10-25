"""Run the fixed M045 study with an audited market-state feature extension.

The frozen CH runner is reused without editing its source or relaxing its gates.
This adapter additionally verifies dependency bytes and the exact declared AST
extension. Controls reference the registered CH plan; its results are joined by
the importer after that study completes.
"""

import ast
import hashlib
import json
from pathlib import Path
import types

import run_zr_refit_research as legacy

DEPENDENCIES = {
    'run_zr_refit_research.py','run_platform_validation.py','zr_market_state.py',
    'train_zr_market_state.py','build_zr_market_candidate.py','build_zr_refit_candidates.py',
    'zr_refit_research_plan.json',
}


def source(path):
    return legacy.source(path)


def derive_shared_component_source(text,identities):
    if identities != ['M045']:
        raise ValueError('The fixed market-state research contains only M045')
    return legacy.derive_shared_component_source(text,identities)


def _function_source(text,name):
    return ast.get_source_segment(text,legacy.function(text,name))


def _registered_transform(path,name):
    text = Path(path).read_text(encoding='utf-8')
    node = legacy.function(text,name)
    namespace = {'ast':ast,'function':_function_source}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]


def verify_market_extension(text,full_source,market_helper,market_builder,refit_builder):
    """Accept only the registered whole component transformation and helpers."""
    legacy.verify_common_feature_source(text,full_source)
    refit = _registered_transform(refit_builder,'inject_refit_components')(full_source)
    expected = _registered_transform(market_builder,'inject_market_components')(refit)
    if legacy.dump(legacy.function(text,'refit_components_main')) != legacy.dump(
            legacy.function(expected,'refit_components_main')):
        raise ValueError('M045 differs from its exact registered market-state transformation')
    helper = ast.parse(Path(market_helper).read_text(encoding='utf-8'))
    actual = ast.parse(text)
    for node in helper.body:
        if isinstance(node,ast.FunctionDef):
            if legacy.dump(node) != legacy.dump(legacy.function(text,node.name)):
                raise ValueError('Embedded market-state helper differs: '+node.name)
        elif isinstance(node,ast.Assign):
            names = [target.id for target in node.targets if isinstance(target,ast.Name)]
            for name in names:
                matching = [item for item in actual.body if isinstance(item,ast.Assign)
                    and any(isinstance(target,ast.Name) and target.id==name for target in item.targets)]
                if len(matching)!=1 or legacy.dump(node)!=legacy.dump(matching[0]):
                    raise ValueError('Embedded market-state constant differs: '+name)


def verify_dependencies(plan):
    registered = plan['dependency_sha256']
    if not DEPENDENCIES.issubset(registered):
        raise ValueError('Register every market research dependency')
    for name,digest in registered.items():
        if Path(name).name != name or legacy.sha(name) != digest:
            raise ValueError('Registered market dependency differs: '+name)
    parent = json.loads(Path('zr_refit_research_plan.json').read_text(encoding='utf-8'))
    reference = plan['control_reference']
    if (reference != dict(plan_id=parent['plan_id'],plan_sha256=legacy.sha('zr_refit_research_plan.json'),
                           candidates=['M041','M008','M036'])
            or parent['plan_id']!='zr-refit-models-20261025-ch'):
        raise ValueError('Market controls must reference the fixed CH study plan')
    if plan['variants']!=['M045'] or plan['candidates']!=['M045'] or plan['component_entry']!='M045':
        raise ValueError('The fixed market study evaluates only M045')
    if set(plan['notebooks'])!={'M045','M008','M036'} or set(plan['parameters'])!={'M045'}:
        raise ValueError('Register M045 and its two frozen source controls')
    if plan['calculation_window'] != parent['calculation_window'] or plan['windows'] != parent['windows']:
        raise ValueError('Use the same five fixed CH evaluation windows')
    if len(plan['windows'])!=5:
        raise ValueError('The fixed market research requires five windows')


def validate_inputs(plan):
    verify_dependencies(plan)
    texts = {key:source(item['file']) for key,item in plan['notebooks'].items()}
    verify_market_extension(texts['M045'],texts['M036'],'zr_market_state.py',
                            'build_zr_market_candidate.py','build_zr_refit_candidates.py')
    # Preserve the original common-kernel gate, parameter/cache verification and
    # baseline/full-v3 source fingerprint checks after the extra exact AST gate.
    return legacy.validate_inputs(plan)


def run(plan_path):
    namespace = dict(vars(legacy))
    namespace.update(__file__=__file__,validate_inputs=validate_inputs,
                     derive_shared_component_source=derive_shared_component_source)
    run_registered = types.FunctionType(legacy.run.__code__,namespace,
                                         name='run_registered_market_research',argdefs=legacy.run.__defaults__)
    return run_registered(plan_path)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('plan')
    run(parser.parse_args().plan)
