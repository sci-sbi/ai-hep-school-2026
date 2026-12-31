"""Neural posterior estimation (NPE), i.e., a network that predicts the posterior of the parameters for an observation.

The posterior is modeled by autoregressive normalizing flows, i.e., by a product of one-dimensional conditional
densities::

    p_hat(theta | x) = p_hat(theta_1 | x) p_hat(theta_2 | theta_1, x) p_hat(theta_3 | theta_1, theta_2, x)

Each factor is one flow with a spline, whose parameters are computed by a network from the observation ``x`` and the
preceding parameters. The spline maps the parameter to a variable ``z`` with a standard normal density. The
network is trained on pairs ``(theta, x)`` from the prior and the simulator. The loss is the mean of
``-log p_hat(theta | x)``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from os import PathLike
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .priors import Prior
from .spline import n_spline_parameters, spline, spline_inverse

__all__ = ["NPE", "History"]

ArrayLike = np.ndarray | Tensor
ROWS_AT_ONCE = 1_000_000  #: rows that go through the network together outside the training (memory)


@dataclass(frozen=True)
class History:
    """Losses during a training. The first entry of the losses corresponds to the network before the training."""

    training: np.ndarray  #: mean loss of every epoch on the training pairs
    validation: np.ndarray  #: loss on pairs that were not used for the training
    best_epoch: int  #: the epoch whose weights were kept, the one with the lowest validation loss
    seconds: float  #: duration of the training [s]


def _layers(n_in: int, hidden: Sequence[int], n_out: int) -> nn.Sequential:
    sizes = [n_in, *hidden]
    steps: list[nn.Module] = []
    for a, b in pairwise(sizes):
        steps += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*steps, nn.Linear(sizes[-1], n_out))


class NPE(nn.Module):
    """Network for the posterior ``p_hat(theta | x)``, which is trained on simulated pairs.

    Parameters
    ----------
    prior
        The prior from which the parameters of the pairs are drawn.
    n_inputs
        Number of values of one observation.
    hidden, n_summary
        Hidden layers of the network that processes the observation, and the number of its output values.
    head
        Hidden layers of the small network of each factor.
    bins, bound
        Number of bins of each spline, and the half-width of its nonlinear part.
    seed
        Seed of the initial weights.

    Examples
    --------
    >>> from neutrino_sbi import Box
    >>> prior = Box(mean=(-3, 3))
    >>> theta = prior.sample(2000, seed=1)
    >>> x = theta + np.random.default_rng(2).normal(size=(2000, 4))  # the simulator: four noisy measurements
    >>> npe = NPE(prior, n_inputs=4)
    >>> history = npe.fit(theta, x, epochs=2, verbose=False)
    >>> npe.sample(x[:5], 100).shape
    (100, 5, 1)
    """

    center: Tensor
    scale: Tensor
    x_center: Tensor
    x_scale: Tensor

    def __init__(
        self,
        prior: Prior,
        n_inputs: int,
        *,
        hidden: Sequence[int] = (128, 128),
        n_summary: int = 32,
        head: Sequence[int] = (64, 64),
        bins: int = 8,
        bound: float = 5.0,
        seed: int = 1,
    ) -> None:
        super().__init__()
        self.prior, self.n_inputs, self.bound, n = prior, n_inputs, bound, len(prior.names)
        self.settings = {
            "hidden": tuple(hidden),
            "n_summary": n_summary,
            "head": tuple(head),
            "bins": bins,
            "bound": bound,
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.reader = _layers(n_inputs, hidden, n_summary)
            self.heads = nn.ModuleList([_layers(n_summary + i, head, n_spline_parameters(bins)) for i in range(n)])
        for h in self.heads:  # every spline starts as a straight line
            last = h[-1]  # type: ignore[index]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        for name, size in (("center", n), ("x_center", n_inputs)):
            self.register_buffer(name, torch.zeros(size))
        for name, size in (("scale", n), ("x_scale", n_inputs)):
            self.register_buffer(name, torch.ones(size))

    @property
    def n_weights(self) -> int:
        """Number of trainable weights."""
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------------------------------ densities and samples
    def _tensor(self, v: ArrayLike | Sequence[float]) -> Tensor:
        return torch.as_tensor(v, dtype=self.center.dtype, device=self.center.device)

    def summary(self, x: ArrayLike) -> Tensor:
        """Return the summary of observations ``[N, n_inputs]`` that is used by all factors, ``[N, n_summary]``."""
        return self.reader((self._tensor(x) - self.x_center) / self.x_scale)

    def _log_prob(self, theta: Tensor, summary: Tensor) -> Tensor:
        u, log_det = self.prior.to_free(theta)
        t = (u - self.center) / self.scale
        log_p = log_det - torch.log(self.scale).sum()
        for i, h in enumerate(self.heads):
            z, log_slope = spline(t[:, i], h(torch.cat([summary, t[:, :i]], dim=-1)), self.bound)
            log_p = log_p - 0.5 * z**2 - 0.5 * math.log(2 * math.pi) + log_slope
        return log_p

    @torch.no_grad()
    def log_prob(self, theta: ArrayLike, x: ArrayLike) -> np.ndarray:
        """Return ``log p_hat(theta | x)`` for ``N`` pairs, shape ``[N]``."""
        parts = zip(self._tensor(theta).split(ROWS_AT_ONCE), self._tensor(x).split(ROWS_AT_ONCE), strict=True)
        return torch.cat([self._log_prob(a, self.summary(b)) for a, b in parts]).cpu().numpy()

    @torch.no_grad()
    def sample(self, x: ArrayLike, n: int, seed: int = 1) -> np.ndarray:
        """Draw ``n`` samples from the posterior of every observation.

        Parameters
        ----------
        x
            Observations, shape ``[N, n_inputs]``.
        n
            Samples per observation.
        seed
            Seed of the random numbers.

        Returns
        -------
        numpy.ndarray
            The samples, shape ``[n, N, n_parameters]``.
        """
        summary = self.summary(x)
        generator = torch.Generator().manual_seed(seed)
        out = []
        for part in summary.split(max(1, ROWS_AT_ONCE // n)):
            z = torch.randn(n * len(part), len(self.heads), generator=generator).to(part)
            out.append(self._from_normal(z, part.repeat(n, 1)).reshape(n, len(part), -1).cpu())
        return torch.cat(out, dim=1).numpy()

    def _from_normal(self, z: Tensor, summary: Tensor, given: Tensor | None = None) -> Tensor:
        """Turn normal numbers into parameters. ``given`` holds the first parameters, if they are already known."""
        t = z.new_zeros(len(z), 0) if given is None else given
        for i in range(t.shape[1], len(self.heads)):
            raw = self.heads[i](torch.cat([summary, t], dim=-1))
            t = torch.cat([t, spline_inverse(z[:, i - len(self.heads)], raw, self.bound).unsqueeze(-1)], dim=-1)
        return self.prior.from_free(t * self.scale + self.center)

    # ------------------------------------------------------------------------------------------------------- training
    def fit(
        self,
        theta: ArrayLike,
        x: ArrayLike,
        *,
        epochs: int = 25,
        batch_size: int = 1024,
        learning_rate: float = 1.5e-3,
        validation: float = 0.05,
        seed: int = 1,
        verbose: bool = True,
    ) -> History:
        """Train the network on simulated pairs and keep the weights with the lowest validation loss.

        Parameters
        ----------
        theta, x
            Parameters from the prior, shape ``[N, n_parameters]``, and their observations, shape ``[N, n_inputs]``.
        epochs
            Number of passes through all training pairs.
        batch_size
            Number of pairs per update of the weights.
        learning_rate
            Initial learning rate, which decreases to zero during the training.
        validation
            Fraction of the pairs, taken from the end, that is used for the validation instead of the training.
        seed
            Seed of the order of the pairs.
        verbose
            Print a line per epoch.
        """
        theta_t, x_t = self._tensor(theta), self._tensor(x)
        if len(theta_t) != len(x_t) or not torch.isfinite(x_t).all():
            raise ValueError("theta and x need the same length, and x must not hold NaN or infinite values")
        n = len(theta_t) - max(1, round(validation * len(theta_t)))
        u = self.prior.to_free(theta_t[:n])[0]
        self.center, self.scale = u.mean(0), u.std(0).clamp(min=1e-6)
        self.x_center, self.x_scale = x_t[:n].mean(0), x_t[:n].std(0).clamp(min=1e-6)

        steps = epochs * math.ceil(n / batch_size)
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        generator, start = torch.Generator().manual_seed(seed), time.perf_counter()
        training, valid = [self._loss(theta_t[:n], x_t[:n])], [self._loss(theta_t[n:], x_t[n:])]
        best, best_epoch = self._copy(), 0
        for epoch in range(1, epochs + 1):
            total = 0.0
            for rows in torch.randperm(n, generator=generator).to(x_t.device).split(batch_size):
                loss = -self._log_prob(theta_t[rows], self.summary(x_t[rows])).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
                total += loss.item() * len(rows)
            training.append(total / n)
            valid.append(self._loss(theta_t[n:], x_t[n:]))
            if valid[-1] < min(valid[:-1]):
                best, best_epoch = self._copy(), epoch
            if verbose:
                line = (
                    f"epoch {epoch:2d} of {epochs}: training loss {training[-1]:.3f}, validation loss {valid[-1]:.3f}"
                )
                print(f"{line}, {time.perf_counter() - start:.0f} s", flush=True)
        self.load_state_dict(best)
        return History(np.array(training), np.array(valid), best_epoch, time.perf_counter() - start)

    def _loss(self, theta: Tensor, x: Tensor) -> float:
        return -float(self.log_prob(theta, x).mean())

    def _copy(self) -> dict[str, Tensor]:
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    def save(self, path: str | PathLike[str]) -> Path:
        """Write the weights to a file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in self.state_dict().items()}, out)
        return out

    def load(self, path: str | PathLike[str]) -> NPE:
        """Read weights from a file of :meth:`save` into a network of the same shape."""
        self.load_state_dict(torch.load(path, map_location=self.center.device, weights_only=True))
        return self
