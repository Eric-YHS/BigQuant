"""Wrap a generated factor .py (defining main) into a single-code-cell notebook shaped like the official demo.

usage: python make_nb.py FACTOR.py OUT.ipynb [START END]
"""
import json
import sys

src = open(sys.argv[1], encoding='utf-8').read().rstrip() + '\n'
start = sys.argv[3] if len(sys.argv) > 3 else '2024-03-01 00:00:00'
end = sys.argv[4] if len(sys.argv) > 4 else '2024-03-29 23:59:59'

debug = f'''

if __name__ == '__main__':
    # 本地调试代码；平台调用 main() 时不会执行
    from bigmodule import M
    import structlog

    logger = structlog.get_logger()
    datasources = {{'bar1m': 'cpt_gifp_2026_stock_bar1m'}}
    start_date = '{start}'
    end_date = '{end}'

    logger.info(f"计算因子，区间：{{start_date}} ~ {{end_date}}")
    factor_data = main(datasources, start_date, end_date)
    factor_data['instrument'] = factor_data['instrument'].astype(str)

    # 评估系统：show=True 表示画出评估图表
    result = M.gifp_eval._latest(factor_data=factor_data, show=True)
'''
text = src + debug
nb = {
    'cells': [{
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': text.splitlines(True),
    }],
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'codemirror_mode': {'name': 'ipython', 'version': 3}, 'file_extension': '.py',
                          'mimetype': 'text/x-python', 'name': 'python', 'nbconvert_exporter': 'python',
                          'pygments_lexer': 'ipython3', 'version': '3.11.8'},
    },
    'nbformat': 4,
    'nbformat_minor': 2,
}
with open(sys.argv[2], 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print('notebook written', sys.argv[2], 'chars', len(text))
