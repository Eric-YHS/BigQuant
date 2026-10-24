import importlib.util
from pathlib import Path

import pytest


path = Path(__file__).resolve().parents[1] / "scripts/run_platform_validation.py"
spec = importlib.util.spec_from_file_location("validation_retry_policy", path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionResetError(),
    RuntimeError("HTTP status 408"), RuntimeError("HTTP 409 Conflict"), RuntimeError("HTTP 425"),
    RuntimeError("HTTP 429 Too Many Requests"), RuntimeError("HTTP 503"), RuntimeError("502 server error"),
    RuntimeError("temporarily unavailable"), RuntimeError("interrupted stream")])
def test_transient_failures_retry(error):
    assert runner.recoverable(error)


@pytest.mark.parametrize("error", [RuntimeError("permission denied HTTP 503"),
    ValueError("Missing rate exceeds 40%"), RuntimeError("Binder Error: table not found"),
    ValueError("Invalid argument HTTP 500"), RuntimeError("503 factor values failed validation")])
def test_deterministic_failures_require_diagnosis(error):
    assert not runner.recoverable(error)
