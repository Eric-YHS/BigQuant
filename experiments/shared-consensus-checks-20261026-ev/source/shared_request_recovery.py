"""Register trading-day request boundaries while preserving frozen validation flows."""

import ast
import hashlib
from pathlib import Path


OLD_EARLY = dict(id='FIRST_EARLY_MODEL_2022', start='2022-02-01 00:00:00', end='2022-02-10 23:59:59',
                 prefix_end='2022-02-04 23:59:59', suffix_start='2022-02-08 10:00:00')
NEW_EARLY = dict(id='FIRST_EARLY_MODEL_2022', start='2022-02-07 00:00:00', end='2022-02-18 23:59:59',
                 prefix_end='2022-02-10 23:59:59', suffix_start='2022-02-15 10:00:00')


def recovered_requests(requests):
    if len(requests) != 3 or requests[1] != OLD_EARLY:
        raise ValueError('Review the exact frozen early-model request before boundary recovery')
    result = [dict(item) for item in requests]; result[1] = dict(NEW_EARLY)
    return result


def derived(path, digest, replacements=None):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest: raise ValueError('Frozen recovery dependency differs: ' + str(path))
    tree = ast.parse(data.decode('utf-8'))
    tree.body = [node for node in tree.body if not (isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__')]
    replacements = replacements or {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
            node.value = replacements[node.value]
    ast.fix_missing_locations(tree)
    return tree
