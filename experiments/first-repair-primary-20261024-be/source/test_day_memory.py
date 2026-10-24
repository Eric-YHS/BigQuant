import json
from pathlib import Path

import pandas as pd

from gifp_factor.day_memory import day_memory_main
from gifp_factor.slot_memory import one_slot_memory


def sample():
    return pd.DataFrame(dict(date=pd.to_datetime(['2024-01-16 '+time for time in ['09:45','10:00','10:15']]),
                             instrument='A',factor=[1.,3.,5.]))


def test_complete_first_day_context_and_exact_prediction_audits():
    calls=[]
    def base(datasources,start,end):
        calls.append((start,end))
        frame=sample()
        frame.attrs=dict(model_prediction_counts=frame.groupby('date').size(),
                         year_model_audit=[dict(cutoff='2024-01-01',prediction_rows=3)])
        return frame
    actual=day_memory_main(base,{},'2024-01-16 10:00','2024-01-16 10:15')
    expected=one_slot_memory(sample()).iloc[1:].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected)
    assert calls==[(pd.Timestamp('2024-01-16'),'2024-01-16 10:15')]
    assert actual.attrs==dict(year_model_audit=[dict(cutoff='2024-01-01',prediction_rows=2)])


def test_actual_entry_preserves_midnight_values_and_uses_complete_intraday_context():
    root=Path(__file__).resolve().parents[1]
    notebook=json.loads((root/'notebooks/candidates/M016/factor.ipynb').read_text(encoding='utf-8'))
    namespace={'__name__':'factor_loader'}
    exec(compile(''.join(notebook['cells'][1]['source']),'M016','exec'),namespace)
    def base(datasources,start,end):
        assert pd.Timestamp(start)==pd.Timestamp(start).normalize()
        frame=sample()
        frame.attrs=dict(model_prediction_counts=frame.groupby('date').size(),
                         year_model_audit=[dict(cutoff='2024-01-01',prediction_rows=3)])
        return frame
    namespace['_memory_base_main']=base
    full=namespace['main']({},'2024-01-16','2024-01-16 10:15')
    suffix=namespace['main']({},'2024-01-16 10:00','2024-01-16 10:15')
    pd.testing.assert_frame_equal(full,one_slot_memory(sample()))
    pd.testing.assert_frame_equal(suffix,full.iloc[1:].reset_index(drop=True))
