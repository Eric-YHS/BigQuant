"""Retry complete M061 request validation on actual 2022 trading sessions."""

from pathlib import Path
import sys
from shared_request_recovery import derived, recovered_requests

_path = Path(__file__).with_name('run_shared_robust_checks.py')
exec(compile(derived(_path, '2b938dd899f91a37bcc0d110e8dc6835c89b659858cec4dba849385c7a976789'), str(_path), 'exec'), globals())
REQUESTS = recovered_requests(REQUESTS)

if __name__ == '__main__': run(sys.argv[1])
