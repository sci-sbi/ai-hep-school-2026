"""Checks of the five tasks of the practice. If something is missing, the notebook stops and says in one or two sentences what it is.

The lines of tasks 2 and 3 are tried with known numbers in place of the random ones. So a check never changes the random numbers of the notebook, and the
results are the same with and without it.
"""

import gravitational_waves as gw
import numpy as np
import torch

NUMBER = 30_000  # masses in the training


class NotYet(Exception):
    """A task is not solved yet. The notebook shows only the message."""

    def _render_traceback_(self):
        """Tell Jupyter and Colab what to show instead of the long report about an error."""
        return [f"Not yet. {self}"]


def prior(theta, low, high):
    """Task 1: 30,000 masses, all equally probable."""
    theta = np.asarray(theta)
    if theta.size != NUMBER:
        raise NotYet(f"`theta` should hold {NUMBER:,} masses, and it holds {theta.size:,}.")
    if theta.shape != (NUMBER,):
        raise NotYet(f"`theta` should be one row of {NUMBER:,} masses, and it has the shape {theta.shape}.")
    if theta.min() < low or theta.max() > high:
        raise NotYet(f"All masses should lie between {low} and {high}.")
    share, _ = np.histogram(theta, bins=5, range=(low, high))
    if np.abs(share / NUMBER - 0.2).max() > 0.03:
        raise NotYet(f"All masses between {low} and {high} should be equally probable.")
    print(f"Task 1 is done: {NUMBER:,} masses between {low} and {high}")


class KnownNumbers:
    """Stands in for the random generator: the strength is 10, and the phase is a quarter of a turn."""

    def __init__(self):
        self.next = iter((10.0, np.pi / 2))

    def uniform(self, low, high, size):
        """Return the same known number everywhere."""
        return np.full(size, next(self.next))


def simulator(simulate):
    """Task 2: try the simulator with a known wave and a noise of 1. Every way to write the line gives its own number."""
    names, waves = simulate.__globals__, np.full((4, 2, gw.LENGTH), 3 + 4j)
    rng, noise = names["rng"], gw.noise
    names["rng"], gw.noise = KnownNumbers(), lambda n, rng, kind="training": np.ones((n, 2, gw.LENGTH))
    try:
        x = np.asarray(simulate(waves))
    except NameError as error:
        raise NotYet(f"The line is still missing: {error}.") from None
    finally:
        names["rng"], gw.noise = rng, noise
    if x.shape != waves.shape:
        raise NotYet(f"`x` should have the shape of `wave`, {waves.shape}, and it has the shape {x.shape}.")
    known = {
        -3: "The strength is missing. Without it, the waves are much weaker than the noise, and a network cannot learn anything.",
        -40: "The noise is missing.",
        31: "Take `wave`, which has a random phase, and not `waves`.",
        -30: "The strength belongs only to the wave, and not to the noise.",
    }
    if not np.allclose(x, -39, atol=1e-3):
        raise NotYet(known.get(round(float(x.flat[0])), "`x` should be the strength times the wave, plus the noise."))
    print("Task 2 is done: every measurement is a wave in the noise of the detectors")


class KnownDensities:
    """Stands in for the network: it returns four known values."""

    def log_prob(self, theta, x):
        """Return the logarithm of the density for four simulations."""
        if theta.shape != (4,) or x.shape != (4, 2, gw.LENGTH):
            raise NotYet("`log_prob` takes the masses first, and then the signals.")
        return torch.tensor([1.0, 2.0, 3.0, 6.0])


def loss(batch_loss):
    """Task 3: try the loss with four known densities."""
    try:
        value = batch_loss(KnownDensities(), torch.zeros(4), torch.zeros(4, 2, gw.LENGTH))
    except NameError as error:
        raise NotYet(f"The line is still missing: {error}.") from None
    if not torch.is_tensor(value) or value.dim() > 0:
        raise NotYet("The loss should be one number: take the average over the batch.")
    known = {
        3: "The minus sign is missing. The training makes the loss small, so it would make the density at the true mass small.",
        -12: "Take the average over the batch, and not the sum.",
    }
    if abs(value.item() + 3) > 1e-3:
        raise NotYet(known.get(round(value.item(), 3), "The loss should be the average of minus the logarithm of the density."))
    print("Task 3 is done: a small loss means a high density at the true mass")


def learning(epoch, value, low, high):
    """Stop a training that has found nothing after three epochs: its loss is still the one of the prior."""
    prior_loss = np.log(high - low)
    if not np.isfinite(value):
        raise NotYet("The loss is no number any more. This happens if the training pushes it down without an end: look at the sign in Task 3.")
    if epoch == 3 and not value < prior_loss - 0.3:
        raise NotYet(
            f"After three epochs, the loss is still about log({high - low}) = {prior_loss:.1f}, as for a network that only knows the prior. "
            "It finds no connection between the masses and the signals. Run all cells again from Step 1, one after the other."
        )


def answer(values):
    """Task 4: 10,000 draws from the posterior of GW150914."""
    if np.size(values) != 10_000:
        raise NotYet(f"`answer` should hold 10,000 masses, and it holds {np.size(values):,}.")
    print("Task 4 is done: 10,000 masses that agree with GW150914")


def coverage(inside, tests):
    """Task 5: true or false for every test."""
    if np.shape(inside) != (tests,) or np.asarray(inside).dtype != bool:
        raise NotYet(f"`inside` should hold {tests:,} entries, each of them true or false.")
    if not isinstance(inside, np.ndarray):
        raise NotYet("`inside` should be an array: compare the arrays directly, without a loop.")
    if not 0.55 < inside.mean() < 0.8:
        raise NotYet(f"The true value is inside in {100 * inside.mean():.0f}% of the tests, and about 68% are expected. Compare `theta_test` with both limits, `low` and `high`.")
    print("Task 5 is done")
