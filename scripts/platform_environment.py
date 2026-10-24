"""Record platform package and allocation metadata without account configuration."""

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform

import psutil


versions = {name: importlib.metadata.version(name) for name in ("pandas", "numpy", "pyarrow", "bigmodule")}
versions["python"] = platform.python_version()
result = {"captured_at": datetime.now(timezone.utc).isoformat(), "dependencies": versions,
          "cpu_count": psutil.cpu_count(), "memory_gib": psutil.virtual_memory().total / 2**30}
Path("environment_round2.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result))
