"""Submit a query script to the persistent research server and wait for its output.

usage: python qjob.py NAME QUERY.py [--wait SEC] [--tail N]
Creates a job whose shell part copies the query into agent/q/ and blocks until the server finished it.
"""
import os, subprocess, sys

name, qfile = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
R = '/home/aiuser/work/agent'
sh = (f"cp {R}/q_{name}.py {R}/q/{name}.py\n"
      f"for i in $(seq 1 3000); do [ -f {R}/q/{name}.py.fin ] && break; sleep 1; done\n"
      f"cat {R}/q/{name}.py.out\n")
tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'_{name}.sh')
open(tmp, 'w', newline='\n').write(sh)
here = os.path.dirname(os.path.abspath(__file__))
cmd = [sys.executable, '-I', os.path.join(here, 'rjob.py'), name, '--put', f'{qfile}:q_{name}.py', '--shfile', tmp] + rest
subprocess.check_call(cmd)
