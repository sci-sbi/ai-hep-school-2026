"""Classical reconstruction, i.e., a maximum likelihood fit of the charges and the first hit times of the PMTs."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .detector import SPEED_OF_LIGHT, Detector
from .events import Events

__all__ = ["ClassicalFit", "LightMap"]


class LightMap:
    """Expected charge per MeV of each PMT as a function of the vertex, and typical residual time of the first hit.

    The map is determined from simulated events. The expected charge depends on the radius of the vertex and on the
    angle between the vertex and the PMT. It is the ratio of two histograms, the detected photons and the energies.

    Parameters
    ----------
    events
        Simulated events in the whole detector (100,000 or more).
    detector
        The detector.
    """

    N_RADIUS, N_ANGLE = 60, 96  # cells of the map
    FRONT = np.radians(30)  # a PMT within this angle from the vertex is in front of it

    def __init__(self, events: Events, detector: Detector | None = None) -> None:
        self.detector = detector or Detector()
        truth = events.truth
        if truth is None:
            raise ValueError("a light map needs simulated events, whose truth is known")
        self._table = self._light_table(events, truth)
        self._times = self._time_table(events, truth)

    def _light_table(self, events: Events, truth: np.ndarray) -> np.ndarray:
        level, angle = self._coordinates(truth[:, 1:])
        level = np.broadcast_to(level[:, None], angle.shape)
        bins = (np.linspace(0, 1, self.N_RADIUS + 1), np.linspace(0, np.pi, self.N_ANGLE + 1))
        energy = np.broadcast_to(truth[:, :1], angle.shape)
        light, total = (
            np.histogram2d(level.ravel(), angle.ravel(), bins, weights=w.ravel())[0] for w in (events.charge, energy)
        )
        return np.log(np.maximum(light, 0.5) / total)

    def _time_table(self, events: Events, truth: np.ndarray) -> np.ndarray:
        """Return ``ln(charge)``, the typical residual time and its spread for increasing charges, shape ``[3, n]``.

        The residual time is the first hit time minus the time of flight. It is taken where most light is direct: from
        the events in the middle, and from the PMTs in front of the others. These detect several hundred photons.
        """
        radius, angle = events.radius[:, None], self._coordinates(truth[:, 1:])[1]
        front = (angle < self.FRONT) & (radius < 0.95 * self.detector.reflection_radius)
        use = (events.charge > 0) & (front | (radius < 0.55 * self.detector.radius))
        late, charge = (events.first_hit - self.time_of_flight(truth[:, 1:]))[use], events.charge[use]
        edges = np.unique(np.geomspace(1, charge.max() + 1, 45).round())
        table = []
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            rows = (charge >= low) & (charge < high)
            if rows.sum() >= 200:
                early, middle, end = np.percentile(late[rows], [16, 50, 84])
                table.append((np.log(charge[rows]).mean(), middle, 0.5 * (end - early)))
        return np.array(table).T

    def _coordinates(self, vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Squared radius (0 to 1) and the angle to every PMT (0 to pi)."""
        x, y = vertices[..., 0], vertices[..., 1]
        angle = np.arctan2(y, x)[..., None] - self.detector.angles
        return (x**2 + y**2) / self.detector.radius**2, np.abs((angle + np.pi) % (2 * np.pi) - np.pi)

    def light(self, vertices: np.ndarray) -> np.ndarray:
        """Return the expected charge per MeV of every PMT.

        Parameters
        ----------
        vertices
            Vertices ``(x, y)`` [m], shape ``[..., 2]``.

        Returns
        -------
        numpy.ndarray
            Detected photons per MeV, shape ``[..., n_pmts]``.
        """
        return np.exp(self.log_light(vertices))

    def log_light(self, vertices: np.ndarray) -> np.ndarray:
        """Return the logarithm of :meth:`light` (bilinear in the squared radius and the angle)."""
        level, angle = self._coordinates(np.asarray(vertices))
        i = np.clip(level[..., None] * self.N_RADIUS - 0.5, 0, self.N_RADIUS - 1.001)
        j = np.clip(angle / np.pi * self.N_ANGLE - 0.5, 0, self.N_ANGLE - 1.001)
        i0, j0 = i.astype(np.int64), j.astype(np.int64)
        a, b, t, width = i - i0, j - j0, self._table.ravel(), self.N_ANGLE
        k = i0 * width + j0
        low = (1 - b) * t[k] + b * t[k + 1]
        high = (1 - b) * t[k + width] + b * t[k + width + 1]
        return (1 - a) * low + a * high

    def time_of_flight(self, vertices: np.ndarray) -> np.ndarray:
        """Return the time of flight on the direct path from ``vertices`` to every PMT [ns], shape ``[..., n_pmts]``."""
        path = np.asarray(vertices)[..., None, :] - self.detector.pmts
        return np.hypot(path[..., 0], path[..., 1]) * self.detector.n_scintillator / SPEED_OF_LIGHT

    def residual_time(self, charge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the typical difference between the first hit time and the time of flight, and its spread [ns].

        Both depend on the charge, since the first hit is earlier for a larger number of photons. For a PMT without a
        hit, the spread is infinite.
        """
        level, shift, spread = self._times
        x = np.log(np.maximum(charge, 1))
        return np.interp(x, level, shift), np.where(charge > 0, np.interp(x, level, spread), np.inf)


class ClassicalFit:
    """Maximum likelihood fit of the vertex and the energy.

    The charges follow Poisson distributions with the means of the light map. The first hit times follow Gaussian
    distributions around the time of flight. The unknown start time of the event is determined analytically.

    Parameters
    ----------
    light_map
        The light map.
    """

    def __init__(self, light_map: LightMap) -> None:
        self.map, self.detector = light_map, light_map.detector
        axis = np.arange(-self.detector.radius, self.detector.radius, 0.7)
        grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
        self._grid = grid[np.hypot(*grid.T) < self.detector.radius]

    def fit(self, events: Events, at_once: int = 250) -> np.ndarray:
        """Return the reconstructed ``(E, x, y)`` of each event, shape ``[N, 3]``, computed with several threads."""
        parts = [events[slice(i, i + at_once)] for i in range(0, len(events), at_once)]
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            return np.concatenate(list(pool.map(self._fit, parts)))

    def cost(self, event: Events, vertices: np.ndarray) -> np.ndarray:
        """Return ``-2 ln p(data | E, x, y)`` of one event for vertices ``[P, 2]``, up to a constant, shape ``[P]``."""
        return self._cost(np.asarray(vertices, dtype=np.float64), *(v[0] for v in self._prepare(event)))

    def _prepare(self, events: Events) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Charges, corrected times and weights of the times, each ``[N, S]``. A PMT without a hit has no weight."""
        shift, spread = self.map.residual_time(events.charge)
        time = np.where(events.charge > 0, np.nan_to_num(events.first_hit) - shift, 0)
        return events.charge.astype(np.float64), time, 1 / spread**2

    def _fit(self, events: Events) -> np.ndarray:
        q, time, weight = self._prepare(events)
        best = self._grid[self._cost_on_grid(q, time, weight).argmin(axis=1)]
        for step in (0.18, 0.05):  # look closer around the best vertex, twice
            side = np.arange(-4, 5) * step
            near = best[:, None] + np.stack(np.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2)
            cost = self._cost(near, q[:, None], time[:, None], weight[:, None])
            cost[np.hypot(near[..., 0], near[..., 1]) >= self.detector.radius] = np.inf
            best = near[np.arange(len(near)), cost.argmin(axis=1)]
        return np.column_stack([q.sum(axis=1) / self.map.light(best).sum(axis=1), best])

    def _cost(self, vertices: np.ndarray, charge: np.ndarray, time: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Return ``-2 ln p(data | E, x, y)`` up to a constant, at the best energy and time for every vertex."""
        log_light = self.map.log_light(vertices)
        log_l = (charge * log_light).sum(-1) - charge.sum(-1) * np.log(np.exp(log_light).sum(-1))
        late = time - self.map.time_of_flight(vertices)
        mean = (weight * late).sum(-1) / weight.sum(-1)
        return -2 * log_l + (weight * (late - mean[..., None]) ** 2).sum(-1)

    def _cost_on_grid(self, charge: np.ndarray, time: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Return the same for all events and all vertices of the coarse grid, with matrix products, ``[N, P]``."""
        light, flight = self.map.light(self._grid), self.map.time_of_flight(self._grid)
        log_l = charge @ np.log(light).T - charge.sum(1, keepdims=True) * np.log(light.sum(1))
        total = weight.sum(1, keepdims=True)
        first = (weight * time).sum(1, keepdims=True) - weight @ flight.T
        second = (weight * time**2).sum(1, keepdims=True) - 2 * (weight * time) @ flight.T + weight @ (flight**2).T
        return -2 * log_l + second - first**2 / total
