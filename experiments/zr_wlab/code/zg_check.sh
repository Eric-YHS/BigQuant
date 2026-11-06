cd /home/aiuser/work/agent/wlab
for n in ZG01 ZG02; do python -W ignore smoke.py /home/aiuser/work/submission/$n.ipynb early 2>&1 | grep -E "^\[|rror|secs" | sed "s/^/$n early /"; done
python -W ignore smoke.py /home/aiuser/work/submission/ZG01.ipynb audit 2>&1 | grep -E "^\[|audit|rror|secs" | sed "s/^/ZG01 /"
mv /home/aiuser/work/submission/ZG01.ipynb.m2403.parquet . 2>/dev/null
python -W ignore labcmp.py ZG01.ipynb.m2403.parquet '{"w": {"base": 1.0, "c_lin": 0.2, "c_gb": 0.8, "c_clf5": 0.2, "c_clf12": 0.2, "c_clf25": 0.2, "c_book": 0.0}}' 2>&1 | tail -2
echo ZG_CHECK_DONE
