"""Run an unchanged preparer with Python 3.11-compatible AST serialization."""

import ast
from contextlib import contextmanager
import copy
import inspect
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[1]


def legacy_tree(node):
    """Copy an AST and omit only the empty type_params field added in Python 3.12."""
    result = copy.deepcopy(node)
    for item in ast.walk(result):
        if 'type_params' not in item._fields:
            continue
        parameters = getattr(item, 'type_params', None)
        if not isinstance(parameters, list) or parameters:
            raise ValueError('Legacy AST proof cannot represent nonempty or unavailable type_params')
        item._fields = tuple(field for field in item._fields if field != 'type_params')
    return result


@contextmanager
def legacy_ast_serialization():
    """Patch only this process, preserving every real AST field and restoring dump."""
    original = ast.dump
    if getattr(original, '_preparer_legacy_bridge', False):
        yield
        return
    supports_show_empty = 'show_empty' in inspect.signature(original).parameters
    def legacy_dump(node, annotate_fields=True, include_attributes=False, *, indent=None, show_empty=True):
        options = dict(annotate_fields=annotate_fields, include_attributes=include_attributes, indent=indent)
        if supports_show_empty:
            options['show_empty'] = show_empty
        elif show_empty is not True:
            raise ValueError('This Python version supports only legacy empty-field serialization')
        return original(legacy_tree(node), **options)
    legacy_dump._preparer_legacy_bridge = True
    ast.dump = legacy_dump
    try:
        yield
    finally:
        ast.dump = original


def run_preparer(script, arguments):
    script = Path(script).resolve()
    if script.parent != ROOT/'scripts' or not script.name.startswith('prepare_') or script.suffix != '.py' or not script.is_file():
        raise ValueError('Select an existing repository scripts/prepare_*.py entrypoint')
    previous = sys.argv
    try:
        sys.argv = [str(script), *arguments]
        with legacy_ast_serialization():
            runpy.run_path(str(script), run_name='__main__')
    finally:
        sys.argv = previous


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python scripts/run_preparer_compat.py scripts/prepare_*.py <arguments>')
    run_preparer(sys.argv[1], sys.argv[2:])
