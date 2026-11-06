# Long pipeline for the stronger-GBDT-head experiment (run with nohup; one heavy step at a time).
set -e
cd /home/aiuser/work/agent
L=wlab/run_gbvar.log
echo "$(date +%T) start" >> $L
[ -f /tmp/panel/slots.parquet ] || python -W ignore build_panel.py >> wlab/bp_loose.log 2>&1
echo "$(date +%T) loose panel ok" >> $L
[ -f /tmp/panel/slots3.parquet ] || python -W ignore build_panel3.py >> wlab/bp_strict.log 2>&1
echo "$(date +%T) strict panel ok" >> $L
[ -f /tmp/panel/xcache/meta.json ] || SAVE_X=1 TAG=v3x SLOTS_FILE=slots3.parquet python -W ignore train2.py >> wlab/train2_v3x.log 2>&1
echo "$(date +%T) xcache ok" >> $L
python -W ignore wlab/train_gb2.py A,C,B,D,E >> wlab/train_gb2.log 2>&1
echo "$(date +%T) ALL DONE" >> $L
