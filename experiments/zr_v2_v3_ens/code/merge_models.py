"""Merge per-(seal, component) model files into one models_v3.json for make_final3."""
import json
import os
OUT = '/home/aiuser/work/agent'
TAG = os.environ.get('TAG', 'v3')
cfg = json.load(open(f'{OUT}/config_{TAG}.json'))
models = {}
for sy in cfg['seals']:
    models[str(sy)] = {c['name']: json.load(open(f"{OUT}/models_{TAG}_{sy}_{c['name']}.json")) for c in cfg['components']}
json.dump(models, open(f'{OUT}/models_{TAG}.json', 'w'))
print('merged', {s: list(v) for s, v in models.items()})
