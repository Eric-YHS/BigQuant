import json, subprocess, time
from pathlib import Path
ROOT=Path('/home/aiuser/work'); base=ROOT/'round13_zr'
state={'candidate':'W083','steps':[]}
for mode,out in [('future','w083_future.json'),('short','w083_short.json')]:
 t=time.time(); p=subprocess.run(['python3','round13_zr/validate_candidate_runtime.py','round13_zr/W083.ipynb',mode,'round13_zr/'+out],cwd=str(ROOT),text=True,capture_output=True)
 state['steps'].append({'mode':mode,'returncode':p.returncode,'seconds':round(time.time()-t,1),'stdout':p.stdout[-4000:],'stderr':p.stderr[-2000:]})
 (base/'w083_gate_state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(state,ensure_ascii=False,indent=2))
