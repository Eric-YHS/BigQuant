"""Offline signed frozen-head slot-mask diagnostic; no submission."""
from __future__ import annotations
import json, os, sys, time, traceback
import pandas as pd
from band_lab import evaluate, label_frame
DATASOURCES={"bar1m":"cpt_gifp_2026_stock_bar1m"}
START=os.environ.get("LAB_START","2024-04-01 00:00:00")
END=os.environ.get("LAB_END","2024-06-28 23:59:59")
OUT=os.environ.get("HEAD_OUT","head_signed_slot_lab.json")
WEIGHT=float(os.environ.get("HEAD_W","-0.25"))
MASKS={
 "morning": tuple(range(8)),
 "afternoon": tuple(range(8,16)),
 "late_morning": tuple(range(4,12)),
 "early_day": tuple(range(6)),
 "late_day": tuple(range(10,16)),
 "late_day_no_close": tuple(range(10,15)),
 "late_day_core": tuple(range(10,14)),
 "all": tuple(range(16)),
 "all_except_0945": tuple(i for i in range(16) if i not in {0}),
 "all_except_0945_1130": tuple(i for i in range(16) if i not in {0,7}),
 "all_except_0945_1130_1400": tuple(i for i in range(16) if i not in {0,7,11}),
}
VARIANTS=[x for x in os.environ.get("MASKS","morning,afternoon,late_morning,early_day,late_day,late_day_no_close,late_day_core,all_except_0945,all_except_0945_1130,all_except_0945_1130_1400").split(',') if x]
def load(path):
 nb=json.loads(open(path,encoding='utf-8').read()); ns={"__name__":"__main__"}
 for i,c in enumerate(nb['cells']):
  if c.get('cell_type')=='code': exec(compile(''.join(c['source']),f'<cell{i}>','exec'),ns)
 return ns
def main():
 path=sys.argv[1] if len(sys.argv)>1 else 'round13_zr/W075.ipynb'; rep={"candidate":path,"window":[START,END],"head_weight":WEIGHT,"masks":VARIANTS,"variants":{},"errors":{},"label_source":"cpt_gifp_2026_return","purpose":"offline signed slot-selective frozen-head diagnostic; no submission"}
 try:
  ns=load(path); lab=label_frame(); original_z=ns.get('_hs_original_head_z',ns['_head_z']); bw=ns['BLEND_WEIGHTS']; ns['HEAD_W']=WEIGHT; bw['head']=WEIGHT
  for name in VARIANTS:
   try:
    allowed=set(MASKS[name])
    def masked_z(frame,columns, _orig=original_z, _allowed=allowed):
      out=_orig(frame,columns)
      if 'head' in columns:
       slots=pd.to_datetime(out['date']).dt.strftime('%H%M').map({t:i for i,t in enumerate(ns['SLOT_TIMES'])})
       out.loc[~slots.isin(_allowed),'head']=0.0
      return out
    ns['_head_z']=masked_z
    t0=time.time(); f=ns['main'](DATASOURCES,START,END)
    f=f[['date','instrument','factor']].copy();f['date']=pd.to_datetime(f['date']);f['instrument']=f['instrument'].astype(str);f=f.sort_values(['date','instrument'],kind='mergesort').reset_index(drop=True)
    ev=evaluate(f,lab);ev['factor_rows']=len(f);ev['seconds']=round(time.time()-t0,1);rep['variants'][name]=ev
    print('VARIANT %-28s ic=%.6f icir=%.4f memb_to=%.5f rows=%d %.1fs'%(name,ev['overall_rank_ic'],ev['mean_rank_ic_ir'],ev['turnover_membership'],len(f),ev['seconds']),flush=True)
   except Exception: rep['errors'][name]=traceback.format_exc()[-1800:];print('VARIANT',name,'ERROR',flush=True)
  rep['finished_at']=time.strftime('%Y-%m-%d %H:%M:%S')
 except Exception: rep['errors']['fatal']=traceback.format_exc()[-3000:]
 with open(OUT,'w',encoding='utf-8') as fh:json.dump(rep,fh,ensure_ascii=False,indent=1)
 print('WROTE',OUT,'errors',sorted(rep['errors']),flush=True)
if __name__=='__main__':main()


