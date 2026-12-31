"""Prior distributions of the parameters of the simulated events.

A prior provides random parameters. In addition, it maps its range to the whole space and back, so that the posterior of
the network vanishes outside of this range.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

__all__ = ["Box", "EventPrior", "Prior"]

EDGE = 1e-6  #: values are kept this fraction of the range away from the borders


class Prior(Protocol):
    """Interface between a prior and NPE."""

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the parameters."""
        ...

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        """Draw ``n`` parameters, shape ``[n, len(names)]``."""
        ...

    def to_free(self, theta: Tensor) -> tuple[Tensor, Tensor]:
        """Map parameters to free coordinates ``u``, and return ``log |det du/dtheta|`` as well."""
        ...

    def from_free(self, u: Tensor) -> Tensor:
        """Map free coordinates back to parameters."""
        ...


def _logit(t: Tensor, low: Tensor, high: Tensor) -> tuple[Tensor, Tensor]:
    p = ((t - low) / (high - low)).clamp(EDGE, 1 - EDGE)
    log_p, log_q = torch.log(p), torch.log1p(-p)
    return log_p - log_q, -torch.log(high - low) - log_p - log_q


class Box:
    """Independent parameters, each uniform between two limits.

    Parameters
    ----------
    **limits
        The limits of every parameter by its name.

    Examples
    --------
    >>> prior = Box(energy=(1, 8))
    >>> prior.names, prior.sample(3).shape
    (('energy',), (3, 1))
    """

    def __init__(self, **limits: Sequence[float]) -> None:
        self.names = tuple(limits)
        self.low = np.array([float(a) for a, _ in limits.values()])
        self.high = np.array([float(b) for _, b in limits.values()])
        if not len(self.names) or np.any(self.low >= self.high):
            raise ValueError("every parameter needs a lower and a higher limit, for example Box(energy=(1, 8))")

    def __repr__(self) -> str:
        inside = ", ".join(f"{n}=({a:g}, {b:g})" for n, a, b in zip(self.names, self.low, self.high, strict=True))
        return f"Box({inside})"

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        """Draw ``n`` parameters, shape ``[n, len(names)]``."""
        return np.random.default_rng(seed).uniform(self.low, self.high, (n, len(self.names)))

    def _limits(self, like: Tensor) -> tuple[Tensor, Tensor]:
        return tuple(torch.as_tensor(v, dtype=like.dtype, device=like.device) for v in (self.low, self.high))  # type: ignore[return-value]

    def to_free(self, theta: Tensor) -> tuple[Tensor, Tensor]:
        """Map parameters to free coordinates ``u``, and return ``log |det du/dtheta|`` as well."""
        u, log_det = _logit(theta, *self._limits(theta))
        return u, log_det.sum(-1)

    def from_free(self, u: Tensor) -> Tensor:
        """Map free coordinates back to parameters."""
        low, high = self._limits(u)
        return low + (high - low) * torch.sigmoid(u)


class EventPrior:
    """The prior of energy and vertex ``(E, x, y)``: uniform in the energy and in the disk of the scintillator.

    Parameters
    ----------
    radius
        Radius of the scintillator [m].
    energy
        Limits of the energy [MeV].
    """

    names: tuple[str, ...] = ("E", "x", "y")

    def __init__(self, radius: float, energy: tuple[float, float] = (0.8, 9.0)) -> None:
        self.radius, self.energy = float(radius), (float(energy[0]), float(energy[1]))

    def __repr__(self) -> str:
        return f"EventPrior(radius={self.radius:g}, energy={self.energy})"

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        """Draw ``n`` energies and vertices, shape ``[n, 3]``."""
        rng = np.random.default_rng(seed)
        r, phi = self.radius * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
        return np.stack([rng.uniform(*self.energy, n), r * np.cos(phi), r * np.sin(phi)], axis=-1)

    def energy_to_free(self, energy: Tensor) -> tuple[Tensor, Tensor]:
        """Map energies to the free coordinate, and return ``log(du/dE)`` as well."""
        low, high = (torch.as_tensor(v, dtype=energy.dtype, device=energy.device) for v in self.energy)
        return _logit(energy, low, high)

    def to_free(self, theta: Tensor) -> tuple[Tensor, Tensor]:
        """Map energies and vertices to free coordinates ``u``, and return ``log |det du/dtheta|`` as well.

        The energy goes through a logit, and the vertex is stretched along its radius by ``artanh(r / R) / r``.
        """
        u_e, log_e = self.energy_to_free(theta[..., 0])
        vertex = theta[..., 1:] / self.radius
        q2 = (vertex**2).sum(-1).clamp(1e-12, (1 - EDGE) ** 2)
        q = torch.sqrt(q2)
        stretch = torch.atanh(q) / q
        log_r = torch.log(stretch) - torch.log1p(-q2) - 2 * math.log(self.radius)
        return torch.cat([u_e.unsqueeze(-1), vertex * stretch.unsqueeze(-1)], dim=-1), log_e + log_r

    def from_free(self, u: Tensor) -> Tensor:
        """Map free coordinates back to energies and vertices."""
        low, high = self.energy
        s = torch.sqrt((u[..., 1:] ** 2).sum(-1, keepdim=True)).clamp(min=1e-6)
        vertex = u[..., 1:] * self.radius * torch.tanh(s) / s
        return torch.cat([low + (high - low) * torch.sigmoid(u[..., :1]), vertex], dim=-1)
