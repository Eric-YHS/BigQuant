"""Run the frozen M061 research flow with dynamic actual M060 capture evidence."""

import ast
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

from run_full135_research import sha, parse_metrics
from run_platform_validation import Tee, load_entry, recoverable, save, stamp
from run_zr_refit_checks import compare_frames
from shared_robust_m062 import validate_plan, research_records, WINDOWS, SCOPE, KEYS, checked, frame_contract, bounded_provider


DEPENDENCY_SHA = '421e15a6bc9f869e40d6218f355bdc3c2907b303f57ea9ea25d6663a11a1e4cd'
path = Path(__file__).with_name('run_shared_robust_research.py')
if sha(path) != DEPENDENCY_SHA: raise ValueError('Frozen robust research flow changed')
function = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n, ast.FunctionDef) and n.name == 'run')


class RegisterActualParent(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str):
            return ast.copy_location(ast.Constant(node.value.replace('M061', 'M062').replace('M055', 'M060')), node)
        return node
    def visit_Name(self, node):
        if node.id == 'PARENT_SHA': return ast.copy_location(ast.parse("plan['parent_notebook']['sha256']", mode='eval').body, node)
        return node


function = RegisterActualParent().visit(function)
# Before computing M062, replay the actual parent's whole packaged entry and
# compare every output key/value to the actual captured native main return.
injection = ast.parse('''
parent_namespace,_ = load_entry(checked(plan['parent_notebook']))
parent_namespace['_base_main'] = bounded_provider(base,plan['datasources'],SCOPE)
parent_namespace['tree_components_main'] = bounded_provider(components,plan['datasources'],SCOPE)
parent_replayed = parent_namespace['main'](plan['datasources'],SCOPE['start'],SCOPE['end'])
parent_actual = pd.read_parquet(checked(capture['files']['M060']))
state['parent_packaged_replay_comparison'] = compare_frames(parent_actual,parent_replayed,1e-7,'Actual M060 native versus complete packaged shared replay')
save(state_path,state)
del parent_namespace,parent_replayed,parent_actual
gc.collect()
''').body
count = 0
for node in ast.walk(function):
    if not hasattr(node, 'body') or not isinstance(node.body, list): continue
    for position, statement in enumerate(list(node.body)):
        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'factor' for t in statement.targets):
            node.body[position:position] = injection; count += 1
if count != 1: raise ValueError('Review the fixed packaged-main replay injection boundary')
ast.fix_missing_locations(function)
exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), globals())


if __name__ == '__main__': run(sys.argv[1])
