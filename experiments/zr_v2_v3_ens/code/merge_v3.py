"""Merge per-(seal, component) model files into one models_v3.json for make_final3."""
import json
OUT = '/home/aiuser/work/agent'
cfg = json.load(open(f'{OUT}/config_v3.json'))
models = {}
for sy in cfg['seals']:
    models[str(sy)] = {c['name']: json.load(open(f"{OUT}/models_v3_{sy}_{c['name']}.json")) for c in cfg['components']}
json.dump(models, open(f'{OUT}/models_v3.json', 'w'))
print('merged', {s: list(v) for s, v in models.items()})
