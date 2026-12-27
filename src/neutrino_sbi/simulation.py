"""The simulator: from the energy and the vertex of an event to the charges and first hit times of the PMTs."""

from __future__ import annotations

import numpy as np
import torch

from .detector import Detector
from .events import Events
from .light import Arrivals, follow
from .priors import EventPrior

__all__ = ["draw_uniform", "simulate", "simulate_paths"]


def simulate(
    truth: np.ndarray,
    detector: Detector | None = None,
    *,
    seed: int = 0,
    device: str = "cpu",
    photons_at_once: int = 4_000_000,
) -> Events:
    """Simulate events in the detector.

    Parameters
    ----------
    truth
        True deposited energy and vertex ``(E, x, y)`` of every event [MeV, m, m], shape ``[N, 3]``.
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
        The charge and the first hit time of every PMT, with the truth.

    Examples
    --------
    >>> events = simulate(np.array([[2.0, 0.0, 0.0], [2.0, 17.0, 0.0]]), seed=1)
    >>> events.charge.shape
    (2, 64)
    """
    detector = detector or Detector()
    truth = np.atleast_2d(np.asarray(truth, dtype=np.float32))
    if truth.shape[1] != 3 or np.any(np.hypot(truth[:, 1], truth[:, 2]) > detector.radius):
        raise ValueError("truth must have the shape [N, 3], with every vertex inside the scintillator")
    n, s = len(truth), detector.n_pmts
    generator = torch.Generator(device).manual_seed(seed)
    mean = torch.as_tensor(detector.light_yield * truth[:, 0], dtype=torch.float64, device=device)
    n_photons = torch.poisson(mean, generator=generator).long().cpu().numpy()
    charge, first_hit = np.zeros((n, s), dtype=np.int32), np.full((n, s), np.nan, dtype=np.float32)
    last = np.concatenate([[0], np.cumsum(n_photons)])
    start = 0
    while start < n:
        stop = max(start + 1, int(np.searchsorted(last, last[start] + photons_at_once, side="right")) - 1)
        event = torch.repeat_interleave(torch.as_tensor(n_photons[start:stop], device=device))
        vertex = torch.as_tensor(truth[start:stop, 1:], device=device)[event]
        arrivals = follow(vertex[:, 0], vertex[:, 1], detector, generator)
        charge[start:stop], first_hit[start:stop] = _read_out(arrivals, event, stop - start, detector, generator)
        start = stop
    return Events(charge, first_hit, truth)


def _read_out(
    arrivals: Arrivals, event: torch.Tensor, n: int, detector: Detector, generator: torch.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Count the photons of every PMT and find the time of the first hit."""
    s, seen = detector.n_pmts, arrivals.pmt >= 0
    cell, k = event[seen] * s + arrivals.pmt[seen], int(seen.sum())
    emission = -detector.decay_time * torch.log1p(-torch.rand(k, device=event.device, generator=generator))
    smearing = detector.time_resolution * torch.randn(k, device=event.device, generator=generator)
    time = arrivals.time[seen] + emission + smearing
    charge = torch.bincount(cell, minlength=n * s).reshape(n, s)
    first = torch.full((n * s,), torch.inf, device=event.device).scatter_reduce_(0, cell, time, "amin").reshape(n, s)
    return charge.cpu().numpy(), torch.where(torch.isinf(first), torch.nan, first).cpu().numpy()


def simulate_paths(x: float, y: float, n: int, detector: Detector | None = None, *, seed: int = 0) -> Arrivals:
    """Follow ``n`` photons from the vertex ``(x, y)`` and keep their paths, for a picture."""
    start_x, start_y = torch.full((n,), float(x)), torch.full((n,), float(y))
    generator = torch.Generator().manual_seed(seed)
    return follow(start_x, start_y, detector or Detector(), generator, record=True)


def draw_uniform(
    n: int, detector: Detector | None = None, energy: tuple[float, float] = (0.8, 9.0), *, seed: int = 0
) -> np.ndarray:
    """Draw energies and vertices ``(E, x, y)`` for the training, both uniform, shape ``[n, 3]``."""
    return EventPrior((detector or Detector()).radius, energy).sample(n, seed)
