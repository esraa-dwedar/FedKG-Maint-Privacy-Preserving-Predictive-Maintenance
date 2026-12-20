import math

import pytest
import torch

from fedkg.fl import _poisson_indices
from fedkg.privacy import rdp_sgm, epsilon


def test_poisson_sampler_selects_none_when_probability_zero():
    gen = torch.Generator().manual_seed(42)
    indices = _poisson_indices(100, 0.0, gen)

    assert indices.numel() == 0


def test_poisson_sampler_selects_every_record_when_probability_one():
    gen = torch.Generator().manual_seed(42)
    indices = _poisson_indices(100, 1.0, gen)

    assert torch.equal(indices, torch.arange(100))


def test_poisson_sampler_is_reproducible():
    gen1 = torch.Generator().manual_seed(123)
    gen2 = torch.Generator().manual_seed(123)

    result1 = _poisson_indices(1000, 0.2, gen1)
    result2 = _poisson_indices(1000, 0.2, gen2)

    assert torch.equal(result1, result2)


def test_poisson_sampler_returns_valid_indices():
    gen = torch.Generator().manual_seed(7)
    indices = _poisson_indices(1000, 0.2, gen)

    assert indices.ndim == 1
    assert indices.dtype == torch.long
    assert torch.all(indices >= 0)
    assert torch.all(indices < 1000)
    assert indices.unique().numel() == indices.numel()


def test_rdp_is_zero_when_sampling_probability_is_zero():
    assert rdp_sgm(q=0.0, sigma=1.0, alpha=2) == 0.0


def test_full_sampling_matches_gaussian_rdp():
    alpha = 4
    sigma = 2.0

    result = rdp_sgm(q=1.0, sigma=sigma, alpha=alpha)
    expected = alpha / (2.0 * sigma**2)

    assert math.isclose(result, expected, rel_tol=1e-10)


def test_rdp_increases_with_noise_multiplier_decreasing():
    low_noise = rdp_sgm(q=0.1, sigma=1.0, alpha=4)
    high_noise = rdp_sgm(q=0.1, sigma=2.0, alpha=4)

    assert low_noise > high_noise


def test_epsilon_is_zero_without_training_steps():
    result = epsilon(q=0.1, sigma=1.0, steps=0)

    assert result == 0.0


def test_epsilon_is_finite_for_valid_parameters():
    result = epsilon(q=0.01, sigma=1.0, steps=10)

    assert math.isfinite(result)
    assert result >= 0.0


def test_invalid_sampling_probability_is_rejected():
    with pytest.raises(ValueError):
        rdp_sgm(q=1.5, sigma=1.0, alpha=2)


def test_invalid_rdp_order_is_rejected():
    with pytest.raises((TypeError, ValueError)):
        rdp_sgm(q=0.1, sigma=1.0, alpha=1)


def test_invalid_delta_is_rejected():
    with pytest.raises(ValueError):
        epsilon(q=0.1, sigma=1.0, steps=10, delta=1.0)