"""Simulate limited authorized history without changing the factor notebook."""

import hashlib
import json
from pathlib import Path
import re
import sys

import run_platform_validation as validation


def run(path):
    plan=json.loads(Path(path).read_text(encoding='utf-8'))
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=plan['sensitivity_runner_sha256']:
        raise ValueError('The registered history simulation source changed')
    original_loader=validation.load_entry

    def load_entry(notebook):
        namespace,digest=original_loader(notebook)
        original_main=namespace['main']

        def simulated_main(datasources,start_date,end_date):
            import dai
            original_query=dai.query
            bar=datasources['bar1m']
            pattern=re.compile(r'\bFROM\s+'+re.escape(bar)+r'\b',re.IGNORECASE)
            replacement=f"FROM (SELECT * FROM {bar} WHERE date>=TIMESTAMP '{plan['history_available_from']}') AS history_simulation"

            def query(sql,*args,**kwargs):
                return original_query(pattern.sub(replacement,sql),*args,**kwargs)

            try:
                dai.query=query
                return original_main(datasources,start_date,end_date)
            finally:
                dai.query=original_query

        namespace['main']=simulated_main
        return namespace,digest

    validation.load_entry=load_entry
    try:
        validation.run(path)
    finally:
        validation.load_entry=original_loader


if __name__=='__main__':
    run(sys.argv[1])
