import pytest

from gifp_factor.submission_checks import compare_five


def case(name,**metrics):
    return dict(experiment=name,start='2024-01-01',end='2025-12-30',
                metrics=dict(ic_mean=.03,ic_ir=.6,sharpe_ratio=20,turnover=.8,max_drawdown=.1,**metrics))


def test_five_metric_gate_requires_strict_improvement_in_every_direction():
    before=case('M008')
    after=case('new')
    after['metrics']=dict(ic_mean=.031,ic_ir=.61,sharpe_ratio=21,turnover=.79,max_drawdown=.09)
    assert compare_five(before,after)['all_five_improved']
    for metric in before['metrics']:
        unchanged=dict(after,metrics=dict(after['metrics']))
        unchanged['metrics'][metric]=before['metrics'][metric]
        assert not compare_five(before,unchanged)['all_five_improved']


def test_five_metric_gate_rejects_different_period_and_invalid_values():
    before=case('M008')
    after=case('new')
    after['end']='2025-02-28'
    with pytest.raises(ValueError,match='same evaluation'):
        compare_five(before,after)
    after['end']=before['end']
    after['metrics']['ic_mean']=float('nan')
    with pytest.raises(ValueError,match='finite'):
        compare_five(before,after)
