import json, subprocess, time
from pathlib import Path
ROOT=Path('/home/aiuser/work')
cmd=['python3','round13_zr/validate_candidate_runtime.py','round13_zr/W078.ipynb','full','round13_zr/w078_full.json']
t=time.time(); print('START full',flush=True)
p=subprocess.run(cmd,cwd=str(ROOT),text=True,capture_output=True)
state={'candidate':'W078','mode':'full','returncode':p.returncode,'seconds':round(time.time()-t,1),'stdout':p.stdout[-5000:],'stderr':p.stderr[-5000:]}
(ROOT/'round13_zr'/'w078_full_state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(state,ensure_ascii=False,indent=2),flush=True)
