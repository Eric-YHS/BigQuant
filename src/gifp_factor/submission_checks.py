"""Compare the five official metrics from exactly matched research periods."""

import math


DIRECTIONS={'ic_mean':1,'ic_ir':1,'sharpe_ratio':1,'turnover':-1,'max_drawdown':-1}


def compare_five(baseline,candidate):
    if any(baseline[key]!=candidate[key] for key in ('start','end')):
        raise ValueError('Compare the same evaluation period')
    records={}
    for metric,direction in DIRECTIONS.items():
        before=float(baseline['metrics'][metric])
        after=float(candidate['metrics'][metric])
        if not math.isfinite(before) or not math.isfinite(after):
            raise ValueError('Official metrics must be finite')
        records[metric]=dict(baseline=before,candidate=after,change=after-before,
                             improved=direction*(after-before)>0)
    return dict(baseline=baseline['experiment'],candidate=candidate['experiment'],
                start=baseline['start'],end=baseline['end'],metrics=records,
                all_five_improved=all(value['improved'] for value in records.values()))
