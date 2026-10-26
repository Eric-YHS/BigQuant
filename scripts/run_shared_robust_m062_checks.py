"""Run the fixed fresh-native request flow with exact dynamic M062 scored rows."""

import ast
import gc
import json
import os
from pathlib import Path
import sys
import time

from run_full135_research import sha
from run_platform_validation import load_entry, recoverable, save, stamp
from run_zr_refit_checks import compare_frames
from shared_robust_m062 import validate_plan, research_records, REQUESTS, checked


path = Path(__file__).with_name('run_shared_robust_checks.py')
if sha(path) != '2b938dd899f91a37bcc0d110e8dc6835c89b659858cec4dba849385c7a976789':
    raise ValueError('Frozen robust actual-native request flow changed')
function = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n, ast.FunctionDef) and n.name == 'run')
for node in ast.walk(function):
    if isinstance(node, ast.Constant) and isinstance(node.value, str): node.value = node.value.replace('M061', 'M062')
ast.fix_missing_locations(function)
exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), globals())


if __name__ == '__main__': run(sys.argv[1])
