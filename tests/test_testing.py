import numpy as np

from selective_inference_sim.testing import FeatureTestResult, compute_feature_tests, pearson_test


def test_pearson_test_detects_strong_linear_association():
    x = np.arange(20, dtype=float)
    y = x + 0.01

    result = pearson_test(x, y, feature_index=2)

    assert isinstance(result, FeatureTestResult)
    assert result.feature_index == 2
    assert result.statistic > 0.99
    assert result.p_value < 1e-10


def test_compute_feature_tests_returns_one_result_per_column():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(25, 4))
    y = rng.normal(size=25)

    results = compute_feature_tests(x, y)

    assert len(results) == 4
    assert [result.feature_index for result in results] == [0, 1, 2, 3]
    assert all(0.0 <= result.p_value <= 1.0 for result in results)


def test_compute_feature_tests_rejects_mismatched_lengths():
    x = np.ones((10, 2))
    y = np.ones(9)

    try:
        compute_feature_tests(x, y)
    except ValueError as exc:
        assert "same number of rows" in str(exc)
    else:
        raise AssertionError("expected ValueError")
