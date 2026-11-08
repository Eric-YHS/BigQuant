import json, subprocess, time
from pathlib import Path
ROOT=Path('/home/aiuser/work')
cmds=[('future',['python3','round13_zr/validate_candidate_runtime.py','round13_zr/W078.ipynb','future','round13_zr/w078_future.json']),('short',['python3','round13_zr/validate_candidate_runtime.py','round13_zr/W078.ipynb','short','round13_zr/w078_short.json']),('full',['python3','round13_zr/validate_candidate_runtime.py','round13_zr/W078.ipynb','full','round13_zr/w078_full.json'])]
state={'candidate':'W078','started_at':time.strftime('%Y-%m-%d %H:%M:%S'),'runs':{}}
for name,cmd in cmds:
    t=time.time(); print('START',name,flush=True)
    p=subprocess.run(cmd,cwd=str(ROOT),text=True,capture_output=True)
    state['runs'][name]={'returncode':p.returncode,'seconds':round(time.time()-t,1),'stdout':p.stdout[-4000:],'stderr':p.stderr[-4000:]}
    (ROOT/'round13_zr'/f'w078_{name}_stdout.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
    print('DONE',name,'returncode',p.returncode,flush=True)
    if p.returncode!=0: break
state['finished_at']=time.strftime('%Y-%m-%d %H:%M:%S')
(ROOT/'round13_zr'/'w078_gate_state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(state,ensure_ascii=False,indent=2),flush=True)

