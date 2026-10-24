"""Generate a Playwright JS job that pushes files to the BigQuant studio terminal and runs a script.

Usage:
    python rjob.py NAME [--put LOCAL:REMOTE ...] [--sh "shell command" | --shfile LOCAL_SH] [--wait SEC] [--tail N]

Produces  <repo>/scratch/job_NAME.js  which is then executed with
mcp__playwright__browser_run_code_unsafe(filename=...). The job:
  1. focuses the xterm textarea in the studio page
  2. uploads every --put file as base64 chunks and verifies sha256
  3. runs the shell script in the background (nohup) -> agent/NAME.out / agent/NAME.done
  4. polls for the .done marker up to --wait seconds, returns the tail of the output
"""
import argparse
import base64
import hashlib
import json
import os
import sys

REMOTE_DIR = "/home/aiuser/work/agent"
HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.abspath(os.path.join(HERE, "..", "..", "scratch", "jobs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--put", action="append", default=[], help="LOCAL:REMOTE (REMOTE relative to agent/ or absolute)")
    ap.add_argument("--sh", default=None)
    ap.add_argument("--shfile", default=None)
    ap.add_argument("--wait", type=int, default=60)
    ap.add_argument("--tail", type=int, default=6000)
    ap.add_argument("--poll-only", action="store_true", help="do not upload/run, only poll an earlier job of this name")
    a = ap.parse_args()

    puts = []
    for spec in a.put:
        loc, rem = spec.rsplit(":", 1) if not (len(spec) > 2 and spec[1] == ":" and spec.count(":") == 1) else (spec, None)
        if rem is None:
            raise SystemExit("bad --put spec (need LOCAL:REMOTE): " + spec)
        if not rem.startswith("/"):
            rem = REMOTE_DIR + "/" + rem
        data = open(loc, "rb").read()
        b64 = base64.b64encode(data).decode()
        chunks = [b64[i:i + 2400] for i in range(0, len(b64), 2400)]
        puts.append({"remote": rem, "chunks": chunks, "sha": hashlib.sha256(data).hexdigest(), "n": len(data)})

    script = None
    if a.shfile:
        script = open(a.shfile, "r", encoding="utf-8").read()
    elif a.sh:
        script = a.sh
    if script is not None:
        data = script.replace("\r\n", "\n").encode()
        b64 = base64.b64encode(data).decode()
        puts.append({"remote": f"{REMOTE_DIR}/{a.name}.sh", "chunks": [b64[i:i + 2400] for i in range(0, len(b64), 2400)],
                     "sha": hashlib.sha256(data).hexdigest(), "n": len(data)})

    cfg = {"name": a.name, "remote": REMOTE_DIR, "puts": puts, "run": script is not None,
           "wait": a.wait, "tail": a.tail, "pollOnly": a.poll_only}
    os.makedirs(JOBS, exist_ok=True)
    with open(os.path.join(JOBS, a.name + ".json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    with open(os.path.join(JOBS, "current.json"), "w", encoding="utf-8") as f:
        json.dump({"name": a.name}, f)
    print("job", a.name, "puts:", [(p["remote"], p["n"]) for p in puts])


if __name__ == "__main__":
    main()
