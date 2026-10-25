"""Package one fixed M032 comparison for execution inside the GIFP space."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from build_round12_complement_candidate import ROOT, build


def prepare():
    build()
    plan_path = ROOT / 'configs/round12_complement_plan.json'
    plan = {
        'plan_id': 'consensus-correction-20261025-bp',
        'component_entry': 'M032', 'notebooks': {'M032': 'M032.ipynb'}, 'candidates': ['M032'],
        'windows': [{'id': 'PRIMARY24_25', 'start': '2024-01-01 00:00:00',
                     'end': '2025-12-30 23:59:59', 'role': 'previously_observed_research_period'}],
        'component_cache_reuse': {
            'notebook': '../../corrected/M022.ipynb',
            'notebook_sha256': '396ebd9666a8c0375c0cca5e04cf16f2f8b1dee4ba6b702d5e025a76e6615d64',
            'plan': '../../corrected/team_tree_components_plan.json',
            'directory': '../../corrected/.component-cache/c4d1c80199d73004'},
        'hypothesis': 'Restrict the bounded GBDT change to the direction and smaller magnitude also supported by the linear component.',
        'training_provenance': 'Inherited full-period feature-availability selection remains under review; exploratory comparison.',
        'cloud_working_directory': 'round12_candidates/refinement/consensus',
    }
    encoded = json.dumps(plan, indent=2, ensure_ascii=False) + '\n'
    if plan_path.exists() and plan_path.read_text(encoding='utf-8') != encoded:
        raise ValueError('Existing M032 plan differs; allocate a new plan identifier')
    plan_path.write_text(encoded, encoding='utf-8')
    files = {
        'M032.ipynb': ROOT / 'notebooks/candidates/M032/factor.ipynb',
        'round12_complement_plan.json': plan_path,
        'run_team_tree_research.py': ROOT / 'scripts/run_team_tree_research.py',
        'run_platform_validation.py': ROOT / 'scripts/run_platform_validation.py',
    }
    snapshots = ROOT / 'experiments' / plan['plan_id'] / 'source'
    snapshots.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, path in files.items():
        data = path.read_bytes()
        target = snapshots / name
        if target.exists() and target.read_bytes() != data:
            raise ValueError('Existing M032 source snapshot differs')
        if not target.exists():
            target.write_bytes(data)
        manifest[name] = hashlib.sha256(data).hexdigest()
    manifest_path = snapshots.parent / 'source_manifest.json'
    manifest_text = json.dumps(manifest, indent=2) + '\n'
    if manifest_path.exists() and manifest_path.read_text(encoding='utf-8') != manifest_text:
        raise ValueError('Existing M032 source manifest differs')
    manifest_path.write_text(manifest_text, encoding='utf-8')
    output = ROOT / '.local/m032_consensus_sources.zip'
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.writestr(name, path.read_bytes())
    print(json.dumps({'plan_id': plan['plan_id'], 'package': str(output),
                      'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'files': manifest}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare()
