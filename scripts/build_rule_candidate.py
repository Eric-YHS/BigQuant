"""Build a prepared notebook that keeps the frozen M060 kernel and changes only the assembly.

The candidate inherits every embedded model, feature definition and seal from M060.
Only the assembly step in the final cell changes, so the model path stays byte-identical.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "submissions/M060-20261026-prepared/M060.ipynb"

POST_HELPERS = '''
def _decile_sections(frame,bins):
    """Replace each cross-section by its equal-count bucket centres (no time dependence)."""
    values = frame['factor'].to_numpy(dtype=float)
    codes,_ = __import__('pandas').factorize(frame['date'])
    rank = __import__('pandas').Series(values).groupby(codes).rank(method='average').to_numpy()
    count = __import__('pandas').Series(values).groupby(codes).transform('count').to_numpy()
    bucket = __import__('numpy').minimum((rank/(count+1)*bins).astype(int),bins-1)
    frame = frame.copy()
    frame['factor'] = (bucket+.5)/bins-.5
    return frame
'''

CELL_TEMPLATE = '''# __CANDIDATE__ assembly: __NOTE__
__CANDIDATE___SPEC = dict(BLEND_SPEC, __OVERRIDES__)
__EXTRA__

def main(datasources,start_date,end_date):
    frame = blend_main(_base_main,tree_components_main,datasources,start_date,end_date,__CANDIDATE___SPEC)
    __POST__
    return frame[['date','instrument','factor']]
'''


def code_sha(notebook: dict) -> str:
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    return hashlib.sha256(code.encode()).hexdigest()


def build(spec: dict) -> dict:
    candidate = spec["candidate"]
    overrides = spec.get("overrides", {})
    post = spec.get("post")
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    notebook = json.loads(PARENT.read_text(encoding="utf-8"))
    metadata = dict(notebook["metadata"])
    gifp = dict(metadata["gifp"])
    gifp.update(
        experiment=candidate,
        kind=spec["kind"],
        parent_notebook_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        parent_experiment="M060",
        assembly_design={
            "overrides": overrides,
            "post_processing": post,
            "component_weights": {"lin": 0.5, "gb": 1.0, "clf5": 1.0, "clf12": 1.0,
                                  "clf25": 1.0, "book": 0.5},
            "model_kernel": "unchanged from M060",
        },
    )
    metadata["gifp"] = gifp
    notebook["metadata"] = metadata
    extra = POST_HELPERS if post else ""
    post_line = ""
    if post and post["kind"] == "decile":
        post_line = f"frame = _decile_sections(frame,{post['bins']})"
    cell = (CELL_TEMPLATE
            .replace("__CANDIDATE__", candidate)
            .replace("__NOTE__", spec["note"])
            .replace("__OVERRIDES__",
                     ", ".join(f"{k}={v!r}" for k, v in overrides.items()))
            .replace("__EXTRA__", extra)
            .replace("__POST__", post_line))
    notebook["cells"] = [
        {"cell_type": "markdown", "id": f"{candidate.lower()}-00", "metadata": {},
         "source": f"# {candidate} · {spec['title']}\n"},
        parent["cells"][1],
        {"cell_type": "code", "execution_count": None, "id": f"{candidate.lower()}-01",
         "metadata": {}, "outputs": [], "source": cell},
    ]
    dest = ROOT / "submissions" / spec["dest_dir"] / f"{candidate}.ipynb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    return {
        "candidate": candidate,
        "file": str(dest.relative_to(ROOT)),
        "file_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "code_sha256": code_sha(notebook),
        "parent_code_sha256": code_sha(parent),
        "model_cell_unchanged": notebook["cells"][1] == parent["cells"][1],
    }


if __name__ == "__main__":
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(build(payload), ensure_ascii=False, indent=2))
