import numpy as np

from selective_inference_sim.data import SimulatedData, generate_gaussian_linear_data


def test_generate_null_data_shapes_and_beta():
    rng = np.random.default_rng(123)
    data = generate_gaussian_linear_data(n=20, p=5, rng=rng)

    assert isinstance(data, SimulatedData)
    assert data.x.shape == (20, 5)
    assert data.y.shape == (20,)
    assert data.beta.shape == (5,)
    assert np.all(data.beta == 0.0)


def test_generate_sparse_alternative_sets_requested_coefficients():
    rng = np.random.default_rng(123)
    data = generate_gaussian_linear_data(
        n=30,
        p=6,
        nonzero_indices=(1, 4),
        effect_size=0.75,
        rng=rng,
    )

    assert data.beta.tolist() == [0.0, 0.75, 0.0, 0.0, 0.75, 0.0]
    assert data.x.shape == (30, 6)
    assert data.y.shape == (30,)


def test_generate_data_is_deterministic_with_same_seed():
    first = generate_gaussian_linear_data(n=10, p=3, rng=np.random.default_rng(9))
    second = generate_gaussian_linear_data(n=10, p=3, rng=np.random.default_rng(9))

    np.testing.assert_allclose(first.x, second.x)
    np.testing.assert_allclose(first.y, second.y)
    np.testing.assert_allclose(first.beta, second.beta)
