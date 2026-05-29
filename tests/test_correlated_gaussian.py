import numpy as np
import pytest

from selective_inference_sim.correlated_gaussian import (
    ar1_covariance,
    block_covariance,
    conditional_gaussian_parameters,
    draw_correlated_gaussian_statistics,
    equicorrelation_covariance,
    factor_covariance,
)


@pytest.mark.parametrize(
    "covariance",
    [
        equicorrelation_covariance(p=8, rho=0.3),
        ar1_covariance(p=8, rho=0.6),
        block_covariance(p=8, block_size=4, rho=0.5),
        factor_covariance(p=8, factor_count=2, loading_scale=0.4),
    ],
)
def test_covariance_builders_return_correlation_matrices(covariance):
    assert covariance.shape == (8, 8)
    np.testing.assert_allclose(covariance, covariance.T)
    np.testing.assert_allclose(np.diag(covariance), np.ones(8))
    assert np.linalg.eigvalsh(covariance).min() > 0.0


def test_draw_correlated_gaussian_statistics_is_reproducible():
    mean = np.array([0.0, 1.0, -0.5])
    covariance = ar1_covariance(p=3, rho=0.4)

    first = draw_correlated_gaussian_statistics(
        mean,
        covariance=covariance,
        rng=np.random.default_rng(123),
    )
    second = draw_correlated_gaussian_statistics(
        mean,
        covariance=covariance,
        rng=np.random.default_rng(123),
    )

    np.testing.assert_allclose(first.statistics, second.statistics)
    np.testing.assert_allclose(first.mean, mean)
    np.testing.assert_allclose(first.covariance, covariance)


def test_conditional_gaussian_parameters_match_known_bivariate_formula():
    covariance = np.array([[1.0, 0.6], [0.6, 1.0]], dtype=np.float64)
    precision = np.linalg.inv(covariance)
    statistics = np.array([1.2, -0.5], dtype=np.float64)

    mean, sd = conditional_gaussian_parameters(
        statistics,
        precision=precision,
        selected_index=0,
        null_mean=np.zeros(2),
    )

    assert mean == pytest.approx(0.6 * statistics[1])
    assert sd == pytest.approx(np.sqrt(1.0 - 0.6**2))
