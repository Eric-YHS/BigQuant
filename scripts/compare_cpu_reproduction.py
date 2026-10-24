"""Compare independently rerun CPU candidates using aggregate official records."""

import json
from pathlib import Path


def compare():
    root=Path(__file__).resolve().parents[1]
    original=json.loads((root/'experiments/cpu-model-preflight-20261023-x/results.json').read_text(encoding='utf-8'))
    rerun=json.loads((root/'experiments/cpu-model-reproduction-20261023-aa/results.json').read_text(encoding='utf-8'))
    if original['status']!='complete' or rerun['status']!='complete':
        raise ValueError('Finish both independent reproduction cases')
    comparisons=[]
    for first in original['completed']:
        second=next(item for item in rerun['completed'] if item['experiment']==first['experiment'])
        if first['notebook_sha256']!=second['notebook_sha256'] or (first['start'],first['end'])!=(second['start'],second['end']):
            raise ValueError('Reproduction inputs changed')
        differences={key:second['metrics'][key]-value for key,value in first['metrics'].items()}
        comparisons.append(dict(experiment=first['experiment'],notebook_sha256=first['notebook_sha256'],
                                metric_differences=differences,all_metrics_within_1e_8=all(abs(value)<=1e-8 for value in differences.values()),
                                ic_within_1e_5=abs(differences['ic_mean'])<=1e-5,
                                monthly_audit_equal=first['cpu_model_audit']==second['cpu_model_audit']))
    result=dict(original_plan=original['plan_id'],reproduction_plan=rerun['plan_id'],comparisons=comparisons)
    (root/'experiments/cpu-reproduction-comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    compare()
