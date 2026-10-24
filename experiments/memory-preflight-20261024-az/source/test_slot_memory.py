import numpy as np
import pandas as pd

from gifp_factor.slot_memory import memory_main,one_slot_memory


def sample():
    return pd.DataFrame(dict(date=pd.to_datetime(['2024-01-02 '+x for x in
        ['09:45','10:00','10:15','11:30','13:15','13:30']]),instrument='A',factor=[0.,1.,2.,3.,4.,5.]))


def test_memory_uses_one_exact_past_slot_and_resets_after_gaps():
    actual=one_slot_memory(sample())
    np.testing.assert_allclose(actual.factor,[0.,.85,1.85,3.,4.,4.85])
    changed=sample()
    changed.loc[changed.date>pd.Timestamp('2024-01-02 10:00'),'factor']=1e10
    np.testing.assert_array_equal(one_slot_memory(changed).factor[:2],actual.factor[:2])


def test_intraday_overlap_warms_previous_slot_and_preserves_model_audit():
    def base(datasources,start,end):
        frame=sample()
        output=frame.loc[frame.date.between(pd.Timestamp(start),pd.Timestamp(end))].copy()
        output.attrs={'year_model_audit':[dict(prediction_rows=len(output))]}
        return output
    full=memory_main(base,{},'2024-01-02','2024-01-02 23:59:59')
    suffix=memory_main(base,{},'2024-01-02 10:00','2024-01-02 23:59:59')
    pd.testing.assert_frame_equal(suffix,full.loc[full.date.ge('2024-01-02 10:00')].reset_index(drop=True),check_flags=False)
    assert suffix.attrs['year_model_audit'][0]['prediction_rows']==5
