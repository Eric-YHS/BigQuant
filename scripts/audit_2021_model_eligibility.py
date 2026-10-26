"""Reconstruct the observed feature catalogue before three 2021 training cutoffs."""

from pathlib import Path
import hashlib
import json


ROOT=Path(__file__).resolve().parents[1]
CUTOFFS=['2021-05-01','2021-07-01','2021-10-01']
SOURCE=ROOT/'experiments/tree-feature-audit-20261025-bv/summary.json'
SOURCE_SHA='adcf551b2adde6a327a6b8876040192eb2a4d8d762f21398f25fa7a9d206838f'


def audit():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Observed monthly availability source changed')
    evidence=json.loads(SOURCE.read_bytes())
    model=json.loads((ROOT/'experiments/zr-full135-early-seals-fit-20261026-dv/parameters.json').read_bytes())
    scopes={}
    for cutoff in CUTOFFS:
        months=[m for m in evidence['months'] if m['start'][:10]<cutoff]
        total=sum(m['present_rows'] for m in months)
        names=months[0]['feature_names']
        counts={k:sum(m['finite_counts'][k] for m in months) for k in names}
        selected=[k for k in names if counts[k]/total>.9]
        if selected!=model['features']:raise ValueError('The available prefix needs a different feature schema: '+cutoff)
        scopes[cutoff]=dict(months=len(months),latest_source_month=months[-1]['start'],present_rows=total,
            finite_counts=counts,selected_feature_names=selected)
    return dict(plan_id='full135-2021-prefix-audit-20261026-dz',status='complete',source=dict(file='tree-feature-audit-20261025-bv/summary.json',sha256=SOURCE_SHA),scopes=scopes)


if __name__=='__main__':
    value=audit();target=ROOT/'experiments'/value['plan_id']/'summary.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(value,indent=2)+'\n').encode()
    if target.exists() and target.read_bytes()!=b:raise ValueError('Frozen prefix audit differs')
    target.write_bytes(b)
    print(json.dumps(dict(status='complete',path=str(target),cutoffs=CUTOFFS)))
