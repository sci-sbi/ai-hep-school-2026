"""The simulator: from the energy and the place of a flash to the charges and times of the sensors."""

from __future__ import annotations

import numpy as np
import torch

from .detector import Detector
from .events import Events
from .light import Arrivals, follow

__all__ = ["simulate", "simulate_paths", "uniform_flashes"]


def simulate(
    flashes: np.ndarray,
    detector: Detector | None = None,
    *,
    seed: int = 0,
    device: str = "cpu",
    photons_at_once: int = 4_000_000,
) -> Events:
    """Simulate flashes in the detector.

    Parameters
    ----------
    flashes
        Energy and place ``(E, x, y)`` of every flash [MeV, m, m], shape ``[N, 3]``.
    detector
        The detector (default: ``Detector()``).
    seed
        Seed of all random numbers.
    device
        ``"cpu"`` or ``"cuda"``.
    photons_at_once
        Number of photons that are followed together. It limits the memory. The random numbers depend on it.

    Returns
    -------
    Events
        The charge and the time of the first photon of every sensor, with the truth.

    Examples
    --------
    >>> events = simulate(np.array([[2.0, 0.0, 0.0], [2.0, 17.0, 0.0]]), seed=1)
    >>> events.charge.shape
    (2, 64)
    """
    detector = detector or Detector()
    flashes = np.atleast_2d(np.asarray(flashes, dtype=np.float32))
    if flashes.shape[1] != 3 or np.any(np.hypot(flashes[:, 1], flashes[:, 2]) > detector.radius):
        raise ValueError("flashes must have the shape [N, 3], with every place inside the scintillator")
    n, s = len(flashes), detector.n_sensors
    generator = torch.Generator(device).manual_seed(seed)
    mean = torch.as_tensor(detector.light_yield * flashes[:, 0], dtype=torch.float64, device=device)
    n_photons = torch.poisson(mean, generator=generator).long().cpu().numpy()
    charge, first = np.zeros((n, s), dtype=np.int32), np.full((n, s), np.nan, dtype=np.float32)
    last = np.concatenate([[0], np.cumsum(n_photons)])
    start = 0
    while start < n:
        stop = max(start + 1, int(np.searchsorted(last, last[start] + photons_at_once, side="right")) - 1)
        event = torch.repeat_interleave(torch.as_tensor(n_photons[start:stop], device=device))
        place = torch.as_tensor(flashes[start:stop, 1:], device=device)[event]
        arrivals = follow(place[:, 0], place[:, 1], detector, generator)
        charge[start:stop], first[start:stop] = _read_out(arrivals, event, stop - start, detector, generator)
        start = stop
    return Events(charge, first, flashes)


def _read_out(
    arrivals: Arrivals, event: torch.Tensor, n: int, detector: Detector, generator: torch.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Count the photons of every sensor and find the first one."""
    s, seen = detector.n_sensors, arrivals.sensor >= 0
    cell, k = event[seen] * s + arrivals.sensor[seen], int(seen.sum())
    emission = -detector.decay * torch.log1p(-torch.rand(k, device=event.device, generator=generator))
    smearing = detector.jitter * torch.randn(k, device=event.device, generator=generator)
    time = arrivals.time[seen] + emission + smearing
    charge = torch.bincount(cell, minlength=n * s).reshape(n, s)
    first = torch.full((n * s,), torch.inf, device=event.device).scatter_reduce_(0, cell, time, "amin").reshape(n, s)
    return charge.cpu().numpy(), torch.where(torch.isinf(first), torch.nan, first).cpu().numpy()


def simulate_paths(x: float, y: float, n: int, detector: Detector | None = None, *, seed: int = 0) -> Arrivals:
    """Follow ``n`` photons of one flash at ``(x, y)`` and keep their ways, for a picture."""
    start_x, start_y = torch.full((n,), float(x)), torch.full((n,), float(y))
    generator = torch.Generator().manual_seed(seed)
    return follow(start_x, start_y, detector or Detector(), generator, record=True)


def uniform_flashes(
    n: int, detector: Detector | None = None, energy: tuple[float, float] = (0.8, 9.0), *, seed: int = 0
) -> np.ndarray:
    """Draw flashes ``(E, x, y)``, uniform in the energy and in the scintillator, shape ``[n, 3]``."""
    detector, rng = detector or Detector(), np.random.default_rng(seed)
    r, phi = detector.radius * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    return np.stack([rng.uniform(*energy, n), r * np.cos(phi), r * np.sin(phi)], axis=-1)
