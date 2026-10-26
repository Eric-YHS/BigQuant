"""Prepare M057/M058 through complete EV request recovery evidence."""

from pathlib import Path
from shared_request_recovery import derived, recovered_requests

_path = Path(__file__).with_name('prepare_shared_consensus_submission.py')
exec(compile(derived(_path, '563626fabd4c3fcc2a250bc49d20c9ea11987f8bc071b79a2ab55eb9d06c5c9a',
    {'shared_consensus_checks_eh_plan.json': 'shared_consensus_checks_ev_plan.json'}), str(_path), 'exec'), globals())
REQUESTS = recovered_requests(REQUESTS)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=sorted(SPECS), required=True)
    for key in ['capture-state', 'research-state', 'checks-state', 'parent-native-state']:
        parser.add_argument('--' + key, required=True)
    prepare(parser.parse_args())
