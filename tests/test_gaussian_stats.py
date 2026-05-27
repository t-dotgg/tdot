import numpy as np
import pytest
from scipy import stats

from selective_inference_sim.gaussian_stats import (
    GaussianStatisticSample,
    draw_gaussian_statistics,
    make_mean_vector,
    one_sided_gaussian_p_value,
)


def test_make_mean_vector_places_sparse_signal():
    means = make_mean_vector(p=5, nonzero_indices=(0, 3), effect_size=0.4)

    np.testing.assert_allclose(means, np.array([0.4, 0.0, 0.0, 0.4, 0.0]))


def test_make_mean_vector_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="p must be at least 1"):
        make_mean_vector(p=0)

    with pytest.raises(ValueError, match="outside 0..2"):
        make_mean_vector(p=3, nonzero_indices=(3,), effect_size=0.2)


def test_draw_gaussian_statistics_is_deterministic_with_seed():
    means = make_mean_vector(p=3, nonzero_indices=(1,), effect_size=0.5)

    first = draw_gaussian_statistics(means, rng=np.random.default_rng(123))
    second = draw_gaussian_statistics(means, rng=np.random.default_rng(123))

    assert isinstance(first, GaussianStatisticSample)
    np.testing.assert_allclose(first.statistics, second.statistics)
    np.testing.assert_allclose(first.means, means)
    assert first.statistics.shape == (3,)


def test_one_sided_gaussian_p_value_matches_scipy_survival_function():
    assert one_sided_gaussian_p_value(0.0) == pytest.approx(0.5)
    assert one_sided_gaussian_p_value(1.25) == pytest.approx(float(stats.norm.sf(1.25)))
