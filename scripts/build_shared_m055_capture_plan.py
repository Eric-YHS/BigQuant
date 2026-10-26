"""Register the immutable EF shared M055 component capture; source files upload separately."""

import json
from pathlib import Path

from run_shared_m055_capture import PARENT_SHA, BASE_SHA, CONTROL_SHA, SCOPE, EARLY, LATE
from run_full135_research import sha


ROOT = Path(__file__).resolve().parents[1]


def build():
    def item(file, digest): return dict(file=file, sha256=digest)
    plan = dict(plan_id='shared-m055-capture-20261026-ef',
        validation_kind='shared_kernel_replay', scope=SCOPE, capture_window=EARLY, late_window=LATE,
        datasources={'bar1m': 'cpt_gifp_2026_stock_bar1m'},
        sources={name: sha(ROOT / 'scripts' / name) for name in [
            'run_shared_m055_capture.py', 'run_full135_research.py', 'run_platform_validation.py', 'run_zr_refit_checks.py']},
        parent_notebook=item('M055.ipynb', PARENT_SHA), baseline_notebook=item('M008.ipynb', BASE_SHA),
        control_notebook=item('M036.ipynb', CONTROL_SHA),
        native_parent=dict(plan=item('native_checks_dx/full135_native_m055_dx_plan.json',
            '3a8c69bbbf1bb1f6f87b60791ac996125d81ac790dfc88d375cc156c06dcf56b'),
            state='native_checks_dx/full135-native-m055-20261026-dx.state.json'),
        base_parts=[dict(file='.early-coverage-base-cache/0ca03a6b813c774c/base.parquet',
            sha256='85dbb3ea42bb83dad92e161ce6044b89df841841465e5024b6c0890f7d5126db',
            manifest='.early-coverage-base-cache/0ca03a6b813c774c/manifest.json',
            start=SCOPE['start'], end='2021-12-31 23:59:59'),
            dict(file='.early-coverage-base-cache/7b73e3c0b933870f/base.parquet',
            sha256='0a0976285e195f55f6423346c82b6d0a65ad6c7e459de4cf87892749e536767e',
            manifest='.early-coverage-base-cache/7b73e3c0b933870f/manifest.json',
            start='2022-01-01 00:00:00', end='2023-12-31 23:59:59'),
            dict(file='../round12_candidates/corrected/.component-cache/c4d1c80199d73004/base.parquet',
            sha256='c664f7169f95fd10b2b65301264319695ff4ec240b93032f4baf188dabdcecb0',
            start='2024-01-01 00:00:00', end=SCOPE['end'])],
        late_components=item('../round13_zr/.zr-successor-cache/b3be925d67f64b33/full-components.parquet',
            '063cf32579e865514271839415b1b95c40161d126c62898df1f45a2bdfb198dd'),
        late_manifest=item('../round13_zr/.zr-successor-cache/b3be925d67f64b33/components.json',
            '3c84af287988518581fa9a99b355ae2b2839c697b81717c47506c8cb0eba1bc4'),
        late_plan=item('../round13_zr/zr_successor_research_plan.json',
            '2b62c5394f22f9eb5ddb4cb7983428f6e328528d41f8f32df2552dc92cf5c956'),
        early_scored=item('early-coverage-m055-20261026-dw-M055-factor.parquet',
            '4a9e1b9c77571abdef960f764155048855424768f081701f2721a9f6023a2abb'),
        late_scored=item('full135-research-m048-20261026-dk-M036-factor.parquet',
            '83bddbbb59a41e0f6b204a483a563348ac014460079a31a18845982a22c808bd'),
        output_directory='.shared-m055-cache/shared-m055-capture-20261026-ef')
    path = ROOT / 'configs/shared_m055_capture_ef_plan.json'
    data = (json.dumps(plan, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    if path.exists() and path.read_bytes() != data:
        raise ValueError('Existing capture registration differs; review or allocate a new identity')
    if not path.exists(): path.write_bytes(data)
    print(str(path), sha(path))


if __name__ == '__main__': build()
