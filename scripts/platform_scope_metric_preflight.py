"""Check the full-range diagnostic's metric adapter against a known baseline."""

import hashlib
import json
from pathlib import Path


def run():
    from bigmodule import M
    from threadpoolctl import threadpool_limits
    from run_cpu_scope_diagnostics import official_metrics
    from run_platform_validation import load_entry

    namespace,digest=load_entry(Path('../cpu_model_candidates/B004.ipynb'))
    expected_digest='f1cb2da95c3a49b497980572e22136f0e31dfe492bea2bb8da0d297782ae56d2'
    if digest!=expected_digest:
        raise ValueError('The known baseline artifact changed')
    expected=dict(ic_mean=.019429022113328535,ic_ir=.27689048814855,sharpe_ratio=11.650099590513857,
                  turnover=.3516816816816817,max_drawdown=.25684106706517373)
    with threadpool_limits(limits=1):
        factor=namespace['main']({'bar1m':'cpt_gifp_2026_stock_bar1m'},'2024-01-01','2024-02-29')
        metrics=official_metrics(M.gifp_eval.v1,factor)
    result=dict(scope='official_metric_adapter_compatibility',reference_plan='pressure45safe-20261023-d',
                reference_case='B004-DEV',notebook_sha256=digest,metrics=metrics,
                metric_differences={key:value-expected[key] for key,value in metrics.items()},
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                diagnostic_script_sha256=hashlib.sha256(Path('run_cpu_scope_diagnostics.py').read_bytes()).hexdigest())
    Path('scope_metric_preflight.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    run()
