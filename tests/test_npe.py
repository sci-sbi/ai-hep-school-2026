"""NPE learns posteriors that are known exactly, and its densities and samples agree."""

import numpy as np
import pytest
import torch

from prob_reco_school import NPE, Box, FlashPrior
from prob_reco_school.spline import n_spline_parameters, spline, spline_inverse


def raw(n: int, bins: int = 8, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, n_spline_parameters(bins), dtype=torch.float64, generator=generator)


def test_a_spline_without_parameters_is_a_straight_line():
    t = torch.linspace(-7, 7, 101, dtype=torch.float64)
    z, log_slope = spline(t, torch.zeros(101, n_spline_parameters(6), dtype=torch.float64), 5.0)
    torch.testing.assert_close(z, t)
    torch.testing.assert_close(log_slope, torch.zeros_like(t))


def test_the_inverse_of_a_spline_is_exact():
    t = torch.linspace(-7, 7, 500, dtype=torch.float64)
    parameters = raw(500)
    torch.testing.assert_close(spline_inverse(spline(t, parameters, 5.0)[0], parameters, 5.0), t, atol=1e-9, rtol=0)


def test_the_slope_of_a_spline_is_its_derivative():
    t = torch.linspace(-4.9, 4.9, 200, dtype=torch.float64, requires_grad=True)
    z, log_slope = spline(t, raw(200, seed=1), 5.0)
    derivative = torch.autograd.grad(z.sum(), t)[0]
    torch.testing.assert_close(torch.log(derivative), log_slope)


@pytest.mark.parametrize("prior", [Box(a=(-1, 2), b=(0, 10)), FlashPrior(17.7)])
def test_the_free_coordinates_of_a_prior_can_be_undone(prior):
    theta = torch.as_tensor(prior.sample(1000, seed=1))
    u, log_det = prior.to_free(theta)
    torch.testing.assert_close(prior.from_free(u), theta, atol=1e-6, rtol=0)
    some = theta[:20].clone().requires_grad_(True)
    full = torch.stack(
        [torch.autograd.functional.jacobian(lambda v: prior.to_free(v[None])[0][0], row) for row in some]
    )
    torch.testing.assert_close(torch.linalg.slogdet(full)[1], log_det[:20])


def test_a_box_needs_sensible_limits():
    with pytest.raises(ValueError, match="lower and a higher"):
        Box(energy=(3, 1))


@pytest.fixture(scope="module")
def gaussian_npe() -> tuple[NPE, float]:
    """The mean of a normal distribution from 5 measurements with a spread of 1. Exact posterior: N(mean, 1 / 5)."""
    prior = Box(mean=(-10, 10))
    theta = prior.sample(40_000, seed=1)
    x = theta + np.random.default_rng(2).normal(size=(40_000, 5))
    npe = NPE(prior, n_inputs=5, hidden=(64,), head=(32,))
    history = npe.fit(theta, x, epochs=15, batch_size=256, verbose=False)
    return npe, history.validation[-1]


def test_npe_finds_the_exact_posterior(gaussian_npe):
    npe, loss = gaussian_npe
    x = np.random.default_rng(3).normal(size=(200, 5)) + np.linspace(-6, 6, 200)[:, None]
    samples = npe.sample(x, 4000)[..., 0]
    assert samples.mean(axis=0) == pytest.approx(x.mean(axis=1), abs=0.12)
    assert samples.std(axis=0).mean() == pytest.approx(np.sqrt(1 / 5), rel=0.05)
    assert loss == pytest.approx(0.5 * np.log(2 * np.pi * np.e / 5), abs=0.04)  # the entropy of the exact posterior


def test_the_density_belongs_to_the_samples(gaussian_npe):
    npe, _ = gaussian_npe
    x, grid = np.full((1, 5), 1.0), np.linspace(-10, 10, 4001)[:, None]
    density = np.exp(npe.log_prob(grid, np.repeat(x, len(grid), axis=0)))
    assert density.sum() * 0.005 == pytest.approx(1, abs=1e-3)
    share = np.mean(npe.sample(x, 50_000)[:, 0, 0] < 1.0)
    assert density[grid[:, 0] < 1.0].sum() * 0.005 == pytest.approx(share, abs=0.01)


def test_training_keeps_the_best_weights():
    """With 60 noisy pairs the network learns them by heart: the best epoch lies long before the last one."""
    prior, rng = Box(a=(0, 1)), np.random.default_rng(4)
    theta = prior.sample(120, seed=5)
    x = theta + rng.normal(0, 0.3, theta.shape)
    npe = NPE(prior, n_inputs=1, hidden=(64, 64))
    history = npe.fit(theta, x, epochs=80, batch_size=60, learning_rate=1e-2, validation=0.5, verbose=False)
    assert history.best_epoch == int(history.validation.argmin())
    assert history.validation[-1] > history.validation.min() + 0.05
    assert -npe.log_prob(theta[60:], x[60:]).mean() == pytest.approx(history.validation.min(), abs=1e-5)


def test_a_network_survives_a_file(tmp_path, gaussian_npe):
    npe, _ = gaussian_npe
    again = NPE(npe.prior, n_inputs=5, hidden=(64,), head=(32,), seed=9).load(npe.save(tmp_path / "npe.pt"))
    x = np.ones((3, 5))
    np.testing.assert_array_equal(npe.sample(x, 10), again.sample(x, 10))


def test_observations_with_missing_values_are_refused():
    with pytest.raises(ValueError, match="NaN"):
        NPE(Box(a=(0, 1)), 1).fit(np.full((10, 1), 0.5), np.full((10, 1), np.nan))
