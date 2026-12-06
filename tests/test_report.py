from rag_eval.report import bootstrap_diff


def test_identical_scores_have_zero_difference():
    mean, low, high = bootstrap_diff([0.2, 0.5, 0.9, 0.4], [0.2, 0.5, 0.9, 0.4])
    assert mean == 0.0 and low == 0.0 and high == 0.0


def test_consistent_improvement_has_an_interval_above_zero():
    baseline = [0.1, 0.2, 0.3, 0.4, 0.5] * 20
    better = [value + 0.1 for value in baseline]
    mean, low, high = bootstrap_diff(baseline, better)
    assert abs(mean - 0.1) < 1e-9
    assert low > 0