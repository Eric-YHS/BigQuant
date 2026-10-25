"""Freeze the single M033 influence-cap extension and its fixed cache plan."""

import json
from pathlib import Path
import zipfile

from build_round3_candidates import write_notebook
from run_current_tree_extension import extension_source, sha, source

ROOT = Path(__file__).resolve().parents[1]


def frozen_write(path, data):
    if path.exists() and path.read_bytes() != data:
        raise ValueError('Existing extension artifact differs: ' + str(path))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def build():
    parent = ROOT / 'notebooks/candidates/M033/factor.ipynb'
    code, spec = extension_source(source(parent))
    metadata = dict(json.loads(parent.read_text(encoding='utf-8'))['metadata']['gifp'])
    for key in ['experiment', 'source_sha256']:
        metadata.pop(key, None)
    metadata.update(blend=spec, parent_experiment='M033', extension_parent_sha256=sha(parent),
        hypothesis='Compare a 0.25-standard-deviation tree correction with M033 at 0.125, retaining the current-response base.',
        feature_audit='pending', parameter_change={'delta_limit': [.5, 1.]})
    write_notebook('M035', '当前截面基底与单一幅度扩展', code, metadata)
    runner = ROOT / 'scripts/run_current_tree_extension.py'
    parent_plan = ROOT / 'configs/current_tree_primary_plan.json'
    previous = json.loads(parent_plan.read_text(encoding='utf-8'))
    candidate = ROOT / 'notebooks/candidates/M035/factor.ipynb'
    plan = dict(plan_id='current-tree-extension-20261025-bx', component_entry='M035',
        notebooks={'M035': 'M035.ipynb'}, candidates=['M035'], notebook_sha256=sha(candidate), script_sha256=sha(runner),
        parent={'file': '../current_tree/M033.ipynb', 'sha256': sha(parent)},
        current_base={'file': '../current_tree/M027.ipynb', 'sha256': sha(ROOT / 'notebooks/candidates/M027/factor.ipynb')},
        tree_source={'file': '../corrected/M022.ipynb', 'sha256': sha(ROOT / 'notebooks/candidates/M022/factor.ipynb')},
        parent_plan={'file': '../current_tree/current_tree_primary_plan.json', 'sha256': sha(parent_plan)},
        calculation_window=previous['calculation_window'], windows=previous['windows'],
        cache={
            'base': {'file': '../current_tree/.current-tree-cache/3c71aa4fb50bc830/current-base.parquet',
                     'sha256': '60aa08ea90616e59eaac4604d8a068977d0077236c8f4b78fdaea7b4959046ce'},
            'tree': {'file': '../corrected/.component-cache/c4d1c80199d73004/tree.parquet',
                     'sha256': 'e921b43db052ea1284e85ffdbe9e8a222eb2ab6e4c59ecfbabe4b7674c038f42'}},
        parameter_change={'delta_limit': [.5, 1.]}, feature_audit='pending',
        hypothesis='Isolate a single influence-cap increase on the fixed M033 current-response base.',
        cloud_working_directory='round12_candidates/refinement')
    plan_path = ROOT / 'configs/current_tree_extension_plan.json'
    frozen_write(plan_path, (json.dumps(plan, indent=2, ensure_ascii=False)+'\n').encode())
    files = {'M035.ipynb': candidate, 'current_tree_extension_plan.json': plan_path,
             'run_current_tree_extension.py': runner, 'run_platform_validation.py': ROOT / 'scripts/run_platform_validation.py',
             'build_current_tree_extension.py': Path(__file__), 'M033.ipynb': parent,
             'M027.ipynb': ROOT / 'notebooks/candidates/M027/factor.ipynb',
             'M022.ipynb': ROOT / 'notebooks/candidates/M022/factor.ipynb', 'current_tree_primary_plan.json': parent_plan}
    snapshot = ROOT / 'experiments' / plan['plan_id'] / 'source'
    for name, path in files.items():
        frozen_write(snapshot / name, path.read_bytes())
    manifest = {name: sha(path) for name, path in files.items()}
    frozen_write(snapshot / 'manifest.json', (json.dumps(manifest, indent=2)+'\n').encode())
    output = ROOT / '.local/m035_extension_sources.zip'
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ['M035.ipynb', 'current_tree_extension_plan.json', 'run_current_tree_extension.py', 'run_platform_validation.py']:
            archive.writestr(name, files[name].read_bytes())
    print(json.dumps({'plan_id': plan['plan_id'], 'zip_sha256': sha(output), 'notebook_sha256': sha(candidate),
                      'runner_sha256': sha(runner), 'plan_sha256': sha(plan_path)}, indent=2))


if __name__ == '__main__':
    build()
