"""Verify exact frozen Notebook copies in a designated workspace directory."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


def run(directory,expected_path):
    expected=json.loads(Path(expected_path).read_text(encoding='utf-8'))
    records=[]
    for item in expected:
        name=item['filename']
        if Path(name).name!=name or not name.endswith('.ipynb'):
            raise ValueError('Expected a single Notebook filename')
        path=Path(directory)/name
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        notebook=json.loads(path.read_text(encoding='utf-8'))
        records.append(dict(experiment=item['experiment'],filename=name,sha256=digest,
                            expected_match=digest==item['notebook_sha256'],
                            metadata_match=notebook['metadata']['gifp']['experiment']==item['experiment']))
    result=dict(observed_at=datetime.now(timezone.utc).isoformat(),files=records,
                all_equal=all(item['expected_match'] and item['metadata_match'] for item in records),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path('submission_batch_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
    if not result['all_equal']:
        raise ValueError('A workspace submission copy differs from its frozen version')


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
