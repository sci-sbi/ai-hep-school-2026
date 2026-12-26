"""NPE for the detector: from the light of the sensors to the energy and the place of the flash."""

from __future__ import annotations

from collections.abc import Callable
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .detector import Detector
from .events import Events
from .neutrinos import ENERGY_RANGE
from .npe import NPE, History
from .priors import FlashPrior
from .spline import spline, spline_inverse

__all__ = ["Reconstruction", "network_input", "turn"]

TIME_SCALE = 20.0  #: the times enter the network in units of this [ns]


def turn(places: np.ndarray, steps: np.ndarray, detector: Detector) -> np.ndarray:
    """Turn places around the center by whole sensors.

    Parameters
    ----------
    places
        Places ``(x, y)`` [m], shape ``[..., N, 2]``.
    steps
        Number of sensors by which every one of the ``N`` events is turned.
    detector
        The detector.
    """
    angle = 2 * np.pi * np.asarray(steps) / detector.n_sensors
    x, y, cos, sin = places[..., 0], places[..., 1], np.cos(angle), np.sin(angle)
    return np.stack([x * cos - y * sin, x * sin + y * cos], axis=-1)


def network_input(events: Events, detector: Detector, turned: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Prepare events for a network.

    The ring of sensors looks the same after a turn by one sensor. Every event is therefore turned until its brightest
    side is at sensor 0. The network then has to learn only one direction instead of all.

    Parameters
    ----------
    events
        The events.
    detector
        The detector.
    turned
        ``False`` leaves the events as they are.

    Returns
    -------
    tuple of numpy.ndarray
        The input of the network, shape ``[N, 2 n_sensors]``: ``ln(1 + charge)`` and the time of the first photon
        relative to the mean of the event. The second array says by how many sensors every event was turned back.
    """
    n, charge = detector.n_sensors, events.charge.astype(np.float32)
    steps = np.zeros(len(events), dtype=np.int64)
    if turned:
        bright = np.arctan2(charge @ np.sin(detector.angles), charge @ np.cos(detector.angles))
        steps = np.round(bright * n / (2 * np.pi)).astype(np.int64) % n
    column = (np.arange(n) + steps[:, None]) % n
    charge, first = np.take_along_axis(charge, column, 1), np.take_along_axis(events.first, column, 1)
    mean = np.nansum(charge * first, axis=1) / np.maximum(charge.sum(axis=1), 1)
    time = np.nan_to_num(first - mean[:, None]) / TIME_SCALE
    return np.concatenate([np.log1p(charge), time], axis=1).astype(np.float32), steps


class Reconstruction:
    """NPE that answers an event with the posterior of ``(E, x, y)``, as ``q(E) q(x | E) q(y | E, x)`` given the light.

    Parameters
    ----------
    detector
        The detector (default: ``Detector()``).
    energy
        Limits of the energy in the simulated examples [MeV].
    turned
        Use the symmetry of the ring (see :func:`network_input`).
    **network
        Settings of :class:`~prob_reco_school.NPE`, for example ``hidden=(256, 256)`` or ``seed=2``.
    """

    def __init__(
        self,
        detector: Detector | None = None,
        *,
        energy: tuple[float, float] = ENERGY_RANGE,
        turned: bool = True,
        **network: Any,
    ) -> None:
        self.detector, self.turned = detector or Detector(), turned
        self.prior = FlashPrior(self.detector.radius, energy)
        self.npe = NPE(self.prior, 2 * self.detector.n_sensors, **network)

    def to(self, device: str) -> Reconstruction:
        """Move the network to ``"cpu"`` or ``"cuda"``."""
        self.npe.to(device)
        return self

    def _pairs(self, events: Events) -> tuple[np.ndarray, np.ndarray]:
        """Return the true parameters in the turned frame and the network input."""
        x, steps = network_input(events, self.detector, self.turned)
        if events.truth is None:
            raise ValueError("this needs simulated events, whose truth is known")
        return np.column_stack([events.energy, turn(events.truth[:, 1:], -steps, self.detector)]).astype(np.float32), x

    def fit(self, events: Events, **training: Any) -> History:
        """Train on simulated events. ``training`` holds the options of :meth:`NPE.fit <prob_reco_school.NPE.fit>`."""
        return self.npe.fit(*self._pairs(events), **training)

    def log_prob(self, events: Events) -> np.ndarray:
        """Return the logarithm of the posterior density at the truth of every event."""
        return self.npe.log_prob(*self._pairs(events))

    def sample(self, events: Events, n: int = 500, seed: int = 1) -> np.ndarray:
        """Draw ``n`` samples ``(E, x, y)`` from the posterior of every event, shape ``[n, N, 3]``."""
        x, steps = network_input(events, self.detector, self.turned)
        samples = self.npe.sample(x, n, seed)
        samples[..., 1:] = turn(samples[..., 1:], steps, self.detector)
        return samples

    @torch.no_grad()
    def energy_density(self, events: Events, energies: np.ndarray) -> np.ndarray:
        """Return the posterior density ``q(E | light)`` of every event at the given energies.

        The energy is the first factor of the chain, so its density is known directly, without samples.

        Parameters
        ----------
        events
            The events.
        energies
            Energies inside the limits of the prior [MeV], shape ``[M]``.

        Returns
        -------
        numpy.ndarray
            The density [1/MeV], shape ``[N, M]``.
        """
        npe, m = self.npe, len(energies)
        u, log_du = self.prior.energy_to_free(npe._tensor(energies))
        t, log_dt = (u - npe.center[0]) / npe.scale[0], log_du - torch.log(npe.scale[0])
        out = []
        for part in npe._tensor(network_input(events, self.detector, self.turned)[0]).split(2000):
            raw = npe.heads[0](npe.summary(part))
            z, log_dz = spline(t.repeat(len(part)), raw.repeat_interleave(m, dim=0), npe.bound)
            log_q = (log_dz - 0.5 * z**2 - 0.5 * np.log(2 * np.pi)).reshape(-1, m) + log_dt
            out.append(torch.exp(log_q).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    @torch.no_grad()
    def radius_average(
        self, events: Events, function: Callable[[np.ndarray], np.ndarray], energies: np.ndarray
    ) -> np.ndarray:
        """Average a function of the radius over the posterior of the place, for given energies.

        This is the integral of ``function(r) q(x, y | E, light)`` over the place. It is computed with a fixed set of
        Gauss points, without random numbers. The points reach 3.75 standard deviations. More of them would lie in the
        far tails, where the network has seen no examples.

        Parameters
        ----------
        events
            The events.
        function
            A smooth function of the radius [m].
        energies
            Energies [MeV], shape ``[M]``.

        Returns
        -------
        numpy.ndarray
            The averages, shape ``[N, M]``.
        """
        npe = self.npe
        points, weights = np.polynomial.hermite_e.hermegauss(7)
        z = npe._tensor(np.stack(np.meshgrid(points, points, indexing="ij"), -1).reshape(-1, 2))
        weight = np.outer(weights, weights).ravel() / weights.sum() ** 2
        levels = npe._tensor([-2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5])  # energies of the event, as normal numbers
        k, m, out = len(levels), len(z), []
        for part in npe._tensor(network_input(events, self.detector, self.turned)[0]).split(2000):
            summary, n = npe.summary(part), len(part)
            t = spline_inverse(levels.repeat(n), npe.heads[0](summary).repeat_interleave(k, dim=0), npe.bound)
            rows = summary.repeat_interleave(k * m, dim=0)
            flashes = (
                npe._from_normal(z.repeat(n * k, 1), rows, given=t.repeat_interleave(m).unsqueeze(-1)).cpu().numpy()
            )
            radius = np.hypot(flashes[:, 1], flashes[:, 2]).reshape(n, k, m)
            energy, average = flashes[:, 0].reshape(n, k, m)[..., 0], function(radius) @ weight
            out.append([np.interp(energies, e, a) for e, a in zip(energy, average, strict=True)])
        return np.concatenate(out)

    def save(self, path: str | PathLike[str]) -> Path:
        """Write the weights of the network to a file."""
        return self.npe.save(path)

    def load(self, path: str | PathLike[str]) -> Reconstruction:
        """Read the weights of a network with the same settings."""
        self.npe.load(path)
        return self
