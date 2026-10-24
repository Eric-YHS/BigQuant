"""Build a standalone competition Notebook from the reviewed source module."""

import hashlib
import json
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]


def build():
    source = (ROOT / "src/gifp_factor/baseline.py").read_text(encoding="utf-8")
    nb = nbf.v4.new_notebook(
        cells=[
            nbf.v4.new_markdown_cell(
                "# 前三档订单簿基线\n\n"
                "在 GIFP 空间运行。因子入口包含完整源代码。"
                "先核对授权开发日期，再运行调试与官方评测。"
            ),
            nbf.v4.new_code_cell(source),
            nbf.v4.new_code_cell(
                "if __name__ == '__main__':\n"
                "    import time\n"
                "    import platform\n"
                "    import importlib.metadata\n"
                "    import dai\n"
                "    # 官方 demo 使用 2024-01 至 2024-03；先跑其中两个交易日。\n"
                "    datasources = {'bar1m': 'cpt_gifp_2026_stock_bar1m'}\n"
                "    start_date = '2024-01-02 00:00:00'\n"
                "    end_date = '2024-01-03 23:59:59'\n"
                "    started = time.perf_counter()\n"
                "    factor_data = main(datasources, start_date, end_date)\n"
                "    print({'rows': len(factor_data), 'elapsed_seconds': time.perf_counter()-started,\n"
                "           'python': platform.python_version(), 'pandas': pd.__version__,\n"
                "           'numpy': np.__version__})\n"
                "    sections = dai.query(\n"
                "        'SELECT date, instrument FROM cpt_gifp_2026_instruments',\n"
                "        filters={'date': [start_date, end_date]}, compression=False).df()\n"
                "    sections['date'] = pd.to_datetime(sections['date'])\n"
                "    coverage = validate_factor(factor_data, sections[['date', 'instrument']], start_date, end_date)\n"
                "    print(coverage.describe().to_string())\n"
                "    print({'columns': list(factor_data.columns), 'sections': len(coverage)})\n"
            ),
            nbf.v4.new_code_cell(
                "if __name__ == '__main__':\n"
                "    from bigmodule import M\n"
                "    evaluation = M.gifp_eval._latest(factor_data=factor_data, show=True)\n"
            ),
        ],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "gifp": {"experiment": "B001", "source_sha256": hashlib.sha256(source.encode()).hexdigest()},
        },
    )
    # Stable cell ids make regenerated Notebooks easy to review.
    for index, cell in enumerate(nb.cells):
        cell["id"] = f"b001-{index:02d}"
    nbf.validate(nb)
    target = ROOT / "notebooks/baseline_sql.ipynb"
    target.write_text(nbf.writes(nb), encoding="utf-8")
    print(json.dumps({"notebook": str(target), "source_sha256": nb.metadata.gifp.source_sha256}))


if __name__ == "__main__":
    build()
