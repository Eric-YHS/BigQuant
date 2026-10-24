"""Build a single-notebook ensemble of several already-validated factor notebooks.

usage: python make_ensemble.py OUT.ipynb NAME1=path1.ipynb:weight1 NAME2=path2.ipynb:weight2 ...

Each child notebook's code is stored verbatim (as a string) and executed in its OWN namespace, so names never collide.
The ensemble standardises every child's factor within each (date) cross-section (two-pass z-score, clipped at 3) and adds
them with fixed weights.  Missing child values are treated as neutral (0).  Output rows = union of the children's rows.
"""
import hashlib
import json
import sys

out_path = sys.argv[1]
specs = []
for a in sys.argv[2:]:
    name, rest = a.split('=', 1)
    path, w = rest.rsplit(':', 1)
    nb = json.load(open(path, encoding='utf-8'))
    src = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    assert 'def main(' in src, path
    specs.append((name, src, float(w), hashlib.sha256(src.encode()).hexdigest()))

children = ',\n'.join(f"        {n!r}: ({w!r}, {s!r})" for n, s, w, _ in specs)
shas = {n: h for n, _, _, h in specs}

code = f'''def main(datasources, start_date, end_date):
    """Ensemble of independently validated factor notebooks (fixed weights, standardised per cross-section).

    Children (source stored verbatim; sha256 of each source below) are run one after another in separate namespaces.
    Every child only uses bars with end time <= the factor time; the ensemble adds no information of its own.
    """
    import gc

    import numpy as np
    import pandas as pd

    CHILD_SHA256 = {shas!r}
    CHILDREN = {{
{children}
    }}

    def zscore_by_date(df):
        g = df.groupby('date')['factor']
        m = g.transform('mean')
        s = g.transform('std').replace(0, np.nan)
        z = ((df['factor'] - m) / s).clip(-3, 3)
        g2 = z.groupby(df['date'])
        z = (z - g2.transform('mean')) / g2.transform('std').replace(0, np.nan)
        return z.clip(-3, 3)

    total = None
    for name, (weight, source) in CHILDREN.items():
        namespace = {{'__name__': 'child_' + name}}
        exec(compile(source, 'child_' + name, 'exec'), namespace)
        part = namespace['main'](datasources, start_date, end_date)[['date', 'instrument', 'factor']].copy()
        part['instrument'] = part['instrument'].astype(str)
        part = part.drop_duplicates(['date', 'instrument'])
        part['z'] = weight * zscore_by_date(part)
        part = part[['date', 'instrument', 'z']].rename(columns={{'z': name}})
        total = part if total is None else total.merge(part, on=['date', 'instrument'], how='outer')
        del namespace, part
        gc.collect()
    names = list(CHILDREN)
    total['factor'] = total[names].fillna(0.0).sum(axis=1)
    result = total[['date', 'instrument', 'factor']]
    result = result.replace([np.inf, -np.inf], np.nan).dropna(subset=['factor'])
    result = result.drop_duplicates(['date', 'instrument'])
    return result.sort_values(['date', 'instrument']).reset_index(drop=True)
'''

debug = '''

if __name__ == '__main__':
    # 本地调试代码；平台调用 main() 时不会执行
    from bigmodule import M

    datasources = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}
    factor_data = main(datasources, '2024-03-01 00:00:00', '2024-03-29 23:59:59')
    factor_data['instrument'] = factor_data['instrument'].astype(str)
    result = M.gifp_eval._latest(factor_data=factor_data, show=True)
'''
text = code + debug
nb = {
    'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': text.splitlines(True)}],
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                 'language_info': {'codemirror_mode': {'name': 'ipython', 'version': 3}, 'file_extension': '.py', 'mimetype': 'text/x-python',
                                   'name': 'python', 'nbconvert_exporter': 'python', 'pygments_lexer': 'ipython3', 'version': '3.11.8'}},
    'nbformat': 4, 'nbformat_minor': 2,
}
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print('ensemble notebook written', out_path, 'children', [n for n, *_ in specs], 'chars', len(text))
