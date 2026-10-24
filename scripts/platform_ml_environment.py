"""Record available CPU model dependencies and a synthetic fit smoke check."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time


def run():
    import numpy as np
    import psutil
    from threadpoolctl import threadpool_limits

    versions = {'python': platform.python_version()}
    for name in ['numpy', 'pandas', 'pyarrow', 'bigmodule', 'scikit-learn', 'lightgbm', 'xgboost']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result = dict(captured_at=datetime.now(timezone.utc).isoformat(), dependencies=versions,
                  cpu_count=psutil.cpu_count(), memory_gib=psutil.virtual_memory().total / 2**30,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  data_scope='synthetic_random_arrays_only')
    if versions['scikit-learn']:
        from sklearn.ensemble import HistGradientBoostingRegressor
        rng = np.random.default_rng(20261023)
        x = rng.normal(size=(500, 6))
        y = x[:, 0] * x[:, 1] + rng.normal(scale=.05, size=500)
        begin = time.perf_counter()
        with threadpool_limits(limits=1):
            model = HistGradientBoostingRegressor(max_iter=20, max_leaf_nodes=7, random_state=20261023).fit(x, y)
            finite = bool(np.isfinite(model.predict(x)).all())
        result['synthetic_fit'] = dict(model='HistGradientBoostingRegressor', finite_predictions=finite,
                                       elapsed_seconds=time.perf_counter() - begin)
    Path('ml_environment.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    run()
