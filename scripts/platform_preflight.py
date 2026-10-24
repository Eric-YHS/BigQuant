"""Inspect authorized dataset metadata and runtime resources inside GIFP."""

import importlib.metadata
import json
import os
import platform
import shutil


def run():
    import dai

    mapping = {"bar1m": "cpt_gifp_2026_stock_bar1m"}
    versions = {"python": platform.python_version()}
    for package in ("pandas", "numpy", "pyarrow", "dai", "bigmodule", "psutil"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "distribution name unavailable"
    print("VERSIONS", json.dumps(versions), flush=True)
    disk = shutil.disk_usage(".")
    resources = {"visible_cpu_count": os.cpu_count(), "disk_free_bytes": disk.free, "disk_total_bytes": disk.total}
    try:
        import psutil
        resources["memory_total_bytes"] = psutil.virtual_memory().total
    except ImportError:
        pass
    print("RESOURCES", json.dumps(resources), flush=True)
    schema = dai.query(f"SELECT * FROM {mapping['bar1m']} LIMIT 0", compression=False).df()
    print("BAR_SCHEMA", json.dumps({column: str(dtype) for column, dtype in schema.dtypes.items()}), flush=True)
    ranges = dai.query(f"""
        SELECT strftime(date, '%Y') AS year,
               MIN(date) AS first_bar, MAX(date) AS last_bar,
               COUNT(*) AS minute_rows, COUNT(DISTINCT CAST(date AS DATE)) AS trading_days
        FROM {mapping['bar1m']}
        GROUP BY 1 ORDER BY 1
    """, filters={"date": ["2021-01-01 00:00:00", "2025-12-31 23:59:59"]}, compression=False).df()
    print("AUTHORIZED_YEAR_RANGES", ranges.to_json(orient="records", date_format="iso"), flush=True)
    pool = dai.query("""
        SELECT strftime(date, '%Y') AS year,
               MIN(date) AS first_section, MAX(date) AS last_section,
               COUNT(DISTINCT date) AS sections, COUNT(*) AS member_rows
        FROM cpt_gifp_2026_instruments GROUP BY 1 ORDER BY 1
    """, filters={"date": ["2021-01-01 00:00:00", "2025-12-31 23:59:59"]}, compression=False).df()
    print("AUTHORIZED_POOL_RANGES", pool.to_json(orient="records", date_format="iso"), flush=True)
    print("PREFLIGHT_COMPLETE", flush=True)


if __name__ == "__main__":
    run()
