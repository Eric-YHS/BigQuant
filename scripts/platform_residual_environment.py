"""Inspect the authorized exposure schema and numerical environment."""

from datetime import datetime,timezone
import importlib.metadata
import json
from pathlib import Path
import platform

import dai
import psutil


columns=['date','instrument','industry_level1_code','SIZE','BETA','MOMENTUM','RESVOL',
         'SIZENL','BTOP','LIQUIDTY','EARNYILD','GROWTH','LEVERAGE']
frame=dai.query('SELECT '+','.join(columns)+' FROM cpt_gifp_2026_exposure LIMIT 0',
                filters={'date':['2021-01-01','2025-12-31']},compression=False).df()
result=dict(captured_at=datetime.now(timezone.utc).isoformat(),
            dependencies={name:importlib.metadata.version(name) for name in ('numpy','pandas','pyarrow','bigmodule','threadpoolctl')},
            cpu_count=psutil.cpu_count(),memory_gib=psutil.virtual_memory().total/2**30,
            exposure_columns={name:str(dtype) for name,dtype in frame.dtypes.items()},schema_rows=len(frame))
result['dependencies']['python']=platform.python_version()
Path('residual_environment.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result))
