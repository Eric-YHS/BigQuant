cd /home/aiuser/work/agent
for p in "2024-01-01 2024-06-30 a" "2024-07-01 2024-12-31 b" "2025-01-01 2025-06-30 c" "2025-07-01 2025-12-31 d"; do
  set -- $p
  setsid nohup python -W ignore wgen.py /home/aiuser/work/submission/W046fix.ipynb rows/w046fix$3 "$1 00:00:00" "$2 23:59:59" > wlab/wgen_w046fix$3.log 2>&1 < /dev/null &
done
sleep 3
ps -eo pid,cmd | grep "wgen.py" | grep -v grep | cut -c1-120
