"""Causal frozen-head calendar mask diagnostic; retrospective only, never a submission."""
from __future__ import annotations
import json, os, sys, time, traceback
import pandas as pd
from band_lab import evaluate, label_frame
DATASOURCES={"bar1m":"cpt_gifp_2026_stock_bar1m"}
START=os.environ.get("LAB_START","2024-10-01 00:00:00")
END=os.environ.get("LAB_END","2024-12-30 23:59:59")
OUT=os.environ.get("HEAD_OUT","head_slot_q4_2024.json")
WEIGHT=float(os.environ.get("HEAD_W","-0.25"))
MASKS={
 "no_head": lambda y: False,
 "head_2024": lambda y: y==2024,
 "head_2025": lambda y: y==2025,
 "head_all": lambda y: True,
}
VARIANTS=[x for x in os.environ.get("MASKS","no_head,head_late_day,head_late_day_no_close,head_late_day_core").split(',') if x]
def load(path):
 nb=json.loads(open(path,encoding='utf-8').read()); ns={"__name__":"__main__"}
 for i,c in enumerate(nb['cells']):
  if c.get('cell_type')=='code': exec(compile(''.join(c['source']),f'<cell{i}>','exec'),ns)
 return ns
def main():
 path=sys.argv[1] if len(sys.argv)>1 else 'round13_zr/W075.ipynb'
 rep={"candidate":path,"window":[START,END],"head_weight":WEIGHT,"masks":VARIANTS,"variants":{},"errors":{},"purpose":"OOS calendar mask diagnostic; no submission","label_source":"cpt_gifp_2026_return"}
 try:
  ns=load(path); lab=label_frame(); original=ns.get('_hs_original_head_z',ns['_head_z']); ns['HEAD_W']=WEIGHT; ns['BLEND_WEIGHTS']['head']=WEIGHT
  for name in VARIANTS:
   try:
    pred=MASKS[name]
    def masked(frame,columns,_orig=original,_pred=pred):
     out=_orig(frame,columns)
     if 'head' in columns:
      dt=pd.to_datetime(out['date'])
      slots=dt.dt.strftime('%H%M').map({t:i for i,t in enumerate(ns['SLOT_TIMES'])})
      years=dt.dt.year
      slot_set = tuple(range(10,15)) if name.endswith('no_close') else (tuple(range(10,14)) if name.endswith('core') else tuple(range(10,16)))
      keep=slots.isin(slot_set) & years.map(_pred)
      out.loc[~keep,'head']=0.0
     return out
    ns['_head_z']=masked
    t0=time.time(); f=ns['main'](DATASOURCES,START,END)
    f=f[['date','instrument','factor']].copy(); f['date']=pd.to_datetime(f['date']); f['instrument']=f['instrument'].astype(str); f=f.sort_values(['date','instrument'],kind='mergesort').reset_index(drop=True)
    ev=evaluate(f,lab); ev['factor_rows']=len(f); ev['seconds']=round(time.time()-t0,1); rep['variants'][name]=ev
    print('VARIANT %-12s ic=%.6f icir=%.4f turnover=%.5f rows=%d %.1fs'%(name,ev.get('overall_rank_ic'),ev.get('mean_rank_ic_ir'),ev.get('turnover_membership'),len(f),ev['seconds']),flush=True)
   except Exception:
    rep['errors'][name]=traceback.format_exc()[-4000:]; print('VARIANT',name,'ERROR',flush=True)
   with open(OUT,'w',encoding='utf-8') as fh: json.dump(rep,fh,ensure_ascii=False,indent=1)
  rep['finished_at']=time.strftime('%Y-%m-%d %H:%M:%S')
 except Exception:
  rep['errors']['fatal']=traceback.format_exc()[-4000:]
 with open(OUT,'w',encoding='utf-8') as fh: json.dump(rep,fh,ensure_ascii=False,indent=1)
 print('WROTE',OUT,'errors',sorted(rep['errors']),flush=True)
if __name__=='__main__': main()




