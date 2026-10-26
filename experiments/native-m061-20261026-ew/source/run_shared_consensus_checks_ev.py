"""Retry complete consensus request validation on actual 2022 trading sessions."""

from pathlib import Path
import sys
from shared_request_recovery import derived, recovered_requests

_path = Path(__file__).with_name('run_shared_consensus_checks.py')
exec(compile(derived(_path, 'ece388291c36333daae2bf28d89c0d8dfb663d0dc6bded12c0a6986c57020bd9'), str(_path), 'exec'), globals())
REQUESTS = recovered_requests(REQUESTS)

if __name__ == '__main__': run(sys.argv[1])
