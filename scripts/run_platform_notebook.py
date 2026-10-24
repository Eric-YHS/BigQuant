"""Execute the uploaded Notebook in the BigQuant terminal and print cell status."""

import argparse
import json
from pathlib import Path


def run(path):
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        source = "".join(source) if isinstance(source, list) else source
        print(f"Running cell {index}", flush=True)
        exec(compile(source, str(path), "exec"), namespace)
        print(f"Completed cell {index}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", nargs="?", default="baseline_sql.ipynb")
    run(parser.parse_args().notebook)
