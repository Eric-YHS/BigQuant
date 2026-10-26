"""Prepare M061 through complete EW request recovery evidence."""

from pathlib import Path
from shared_request_recovery import derived, recovered_requests

_path = Path(__file__).with_name('prepare_shared_robust_submission.py')
exec(compile(derived(_path, '038ae649312c17abab28953947be06b214f6e44fbe6816ba747f035c18c41663',
    {'shared_robust_m061_eo_plan.json': 'shared_robust_m061_ew_plan.json'}), str(_path), 'exec'), globals())
REQUESTS = recovered_requests(REQUESTS)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['capture', 'research', 'checks', 'parent-native']: parser.add_argument('--' + key + '-state', required=True)
    prepare(parser.parse_args())
