"""Propagation of the scintillation photons from the vertex to the PMTs.

A photon propagates on a straight line until it is scattered, absorbed, or reaches the edge of the scintillator. At the
edge, it is either reflected or refracted into the water (Snell's law and the Fresnel equations for unpolarized light).
After the water, it reaches a PMT or the absorbing gap between two PMTs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .detector import SPEED_OF_LIGHT, Detector

__all__ = ["Arrivals", "Path", "follow", "reflection_probability"]

MAX_STEPS = 1000  #: a photon needs a few steps; this limit only stops a loop that would never end


@dataclass(frozen=True)
class Path:
    """The path of one photon, for pictures."""

    points: np.ndarray  #: corners of the path [m], shape ``[n, 2]``
    times: np.ndarray  #: time at every corner after the emission [ns]
    #: What happens at every corner: ``"emitted"``, ``"scattered"``, ``"reflected"`` or ``"refracted"``. The last one is
    #: ``"detected"`` or ``"absorbed"``, in the scintillator or in the black gap between two PMTs.
    corners: tuple[str, ...]

    def until(self, time: float) -> Path:
        """Return the path up to a time [ns]. If the photon is still in flight, the last corner is ``"flying"``."""
        if time >= self.times[-1]:
            return self
        n = int(np.searchsorted(self.times, time, side="right"))
        here = [np.interp(time, self.times, axis) for axis in self.points.T]
        return Path(np.vstack([self.points[:n], here]), np.append(self.times[:n], time), (*self.corners[:n], "flying"))


@dataclass(frozen=True)
class Arrivals:
    """PMT and arrival time of each photon."""

    pmt: Tensor  #: number of the PMT, -1 for a photon that is not detected
    time: Tensor  #: time of flight [ns]
    paths: list[Path]  #: the paths of the photons, if they were recorded


class _Photons:
    """Photons in flight: position, direction, length of the path so far and their number in the list."""

    def __init__(self, x: Tensor, y: Tensor, generator: torch.Generator) -> None:
        angle = 2 * np.pi * torch.rand(len(x), device=x.device, generator=generator)
        self.x, self.y, self.ux, self.uy = x.clone(), y.clone(), torch.cos(angle), torch.sin(angle)
        self.path, self.index = torch.zeros_like(x), torch.arange(len(x), device=x.device)

    def __len__(self) -> int:
        return len(self.x)

    def move(self, distance: Tensor) -> None:
        """Fly straight on."""
        self.x, self.y = self.x + distance * self.ux, self.y + distance * self.uy
        self.path = self.path + distance

    def keep(self, rows: Tensor) -> None:
        """Forget the photons that have arrived or are absorbed."""
        for name in ("x", "y", "ux", "uy", "path", "index"):
            setattr(self, name, getattr(self, name)[rows])


def reflection_probability(cos_in: Tensor, n_in: float, n_out: float) -> tuple[Tensor, Tensor]:
    """Return the probability of a reflection at a boundary, and the cosine of the refracted angle.

    Parameters
    ----------
    cos_in
        Cosine of the angle between the photon and the normal of the boundary.
    n_in, n_out
        Refractive index before and behind the boundary.

    Returns
    -------
    tuple of Tensor
        The Fresnel reflectance for unpolarized light, one for total reflection, and the cosine behind the boundary.
    """
    cos_in = cos_in.clamp(1e-6, 1)
    sin_out = n_in / n_out * torch.sqrt(1 - cos_in**2)
    cos_out = torch.sqrt((1 - sin_out**2).clamp(min=0))
    s = (n_in * cos_in - n_out * cos_out) / (n_in * cos_in + n_out * cos_out)
    p = (n_in * cos_out - n_out * cos_in) / (n_in * cos_out + n_out * cos_in)
    return 0.5 * (s**2 + p**2), cos_out


def _distance_to_circle(x: Tensor, y: Tensor, ux: Tensor, uy: Tensor, radius: float) -> Tensor:
    """Distance from points inside a circle to the circle, along the directions ``(ux, uy)``."""
    b = x * ux + y * uy
    return -b + torch.sqrt((b * b - (x * x + y * y - radius * radius)).clamp(min=0))


def _rotate(x: Tensor, y: Tensor, angle: Tensor) -> tuple[Tensor, Tensor]:
    cos, sin = torch.cos(angle), torch.sin(angle)
    return x * cos - y * sin, x * sin + y * cos


def _scattering_angle(n: int, like: Tensor, generator: torch.Generator) -> Tensor:
    """Angles with the density ``1 + cos^2`` of Rayleigh scattering (by rejection)."""

    def uniform(k: int) -> Tensor:
        return torch.rand(k, device=like.device, generator=generator)

    angle, open_ = 2 * np.pi * uniform(n), torch.arange(n, device=like.device)
    while len(open_):
        open_ = open_[2 * uniform(len(open_)) >= 1 + torch.cos(angle[open_]) ** 2]
        angle[open_] = 2 * np.pi * uniform(len(open_))
    return angle


def _go_around(p: _Photons, rows: Tensor, cos_in: Tensor, radius: float, length: float, g: torch.Generator) -> None:
    """Move totally reflected photons to the point where they are scattered or absorbed.

    On a circle such a photon keeps its angle to the edge and is reflected again and again along equal chords. The
    number of full chords before the next interaction is geometric, and the rest of the path follows a cut exponential.
    """
    chord = (2 * radius * cos_in).clamp(min=1e-4)
    u, v = (torch.rand(len(rows), device=p.x.device, generator=g) for _ in range(2))
    turns = torch.floor(-torch.log(u.clamp(min=1e-30)) * length / chord)
    rest = -length * torch.log1p(v * torch.expm1(-chord / length))
    x, y, ux, uy = p.x[rows], p.y[rows], p.ux[rows], p.uy[rows]
    next_x, next_y = x + chord * ux, y + chord * uy
    angle = turns * torch.atan2(x * next_y - y * next_x, x * next_x + y * next_y)
    (x, y), (ux, uy) = _rotate(x, y, angle), _rotate(ux, uy, angle)
    p.x[rows], p.y[rows], p.ux[rows], p.uy[rows] = x + rest * ux, y + rest * uy, ux, uy
    p.path[rows] += turns * chord + rest


def follow(x: Tensor, y: Tensor, detector: Detector, generator: torch.Generator, *, record: bool = False) -> Arrivals:
    """Propagate one photon from each point ``(x, y)`` in a random direction until it is detected or absorbed.

    Parameters
    ----------
    x, y
        Starting points of the photons [m], shape ``[n]``.
    detector
        The detector.
    generator
        Source of the random numbers.
    record
        Store the path of each photon for a figure. In this case, each reflection is simulated individually.
    """
    n, p = len(x), _Photons(x, y, generator)
    pmt, time = torch.full((n,), -1, device=x.device), torch.zeros_like(x)
    log = _Record(p, detector) if record else None
    length, n1, n2 = detector.attenuation_length, detector.n_scintillator, detector.n_water
    absorbed = length / detector.absorption_length  # probability that an interaction is an absorption
    for _ in range(MAX_STEPS):
        if not len(p):
            break
        free = -length * torch.log1p(-torch.rand(len(p), device=x.device, generator=generator))
        edge = _distance_to_circle(p.x, p.y, p.ux, p.uy, detector.radius)
        p.move(torch.minimum(free, edge))
        interacts, at_edge = free < edge, torch.nonzero(free >= edge).squeeze(1)

        # at the edge: reflected back into the scintillator, or refracted into the water
        nx, ny = p.x[at_edge] / detector.radius, p.y[at_edge] / detector.radius
        cos_in = (p.ux[at_edge] * nx + p.uy[at_edge] * ny).clamp(1e-6, 1)
        probability, cos_out = reflection_probability(cos_in, n1, n2)
        back = torch.rand(len(at_edge), device=x.device, generator=generator) < probability
        total, mirrored = probability >= 1, at_edge[back]
        p.ux[mirrored] -= 2 * cos_in[back] * nx[back]
        p.uy[mirrored] -= 2 * cos_in[back] * ny[back]
        if log is None:
            _go_around(p, at_edge[total], cos_in[total], detector.radius, length, generator)
            interacts[at_edge[total]] = True
        out, bend = at_edge[~back], (cos_out - n1 / n2 * cos_in)[~back]
        ux = n1 / n2 * p.ux[out] + bend * nx[~back]
        uy = n1 / n2 * p.uy[out] + bend * ny[~back]
        water = _distance_to_circle(p.x[out], p.y[out], ux, uy, detector.pmt_radius)
        time[p.index[out]] = (p.path[out] * n1 + water * n2) / SPEED_OF_LIGHT
        phi = torch.atan2(p.y[out] + water * uy, p.x[out] + water * ux)
        nearest = torch.round(phi * detector.n_pmts / (2 * np.pi))
        seen = (phi - nearest * 2 * np.pi / detector.n_pmts).abs() <= detector.half_width
        pmt[p.index[out[seen]]] = nearest[seen].long() % detector.n_pmts

        # in the scintillator: absorbed, or scattered into a new direction
        lost = interacts & (torch.rand(len(p), device=x.device, generator=generator) < absorbed)
        scattered = torch.nonzero(interacts & ~lost).squeeze(1)
        angle = _scattering_angle(len(scattered), p.x, generator)
        p.ux[scattered], p.uy[scattered] = _rotate(p.ux[scattered], p.uy[scattered], angle)
        if log is not None:
            log.step(p, {"reflected": mirrored, "scattered": scattered, "absorbed": lost, "refracted": out})
            log.arrive(p.index[out], p.x[out] + water * ux, p.y[out] + water * uy)
        alive = ~lost
        alive[out] = False
        p.keep(alive)
    return Arrivals(pmt, time, log.paths(pmt, time) if log is not None else [])


class _Record:
    """Writes down the corners of the path of every photon."""

    def __init__(self, p: _Photons, detector: Detector) -> None:
        self.delay = detector.n_scintillator / SPEED_OF_LIGHT
        self.points = [[(float(a), float(b))] for a, b in zip(p.x, p.y, strict=True)]
        self.times, self.corners = [[0.0] for _ in range(len(p))], [["emitted"] for _ in range(len(p))]

    def step(self, p: _Photons, what: dict[str, Tensor]) -> None:
        """Add the point that every photon has reached, and what happens there to the given rows of ``p``."""
        for i, a, b, path in zip(p.index.tolist(), p.x.tolist(), p.y.tolist(), p.path.tolist(), strict=True):
            self.points[i].append((a, b))
            self.times[i].append(path * self.delay)
        for name, rows in what.items():
            for i in p.index[rows].tolist():
                self.corners[i].append(name)

    def arrive(self, index: Tensor, x: Tensor, y: Tensor) -> None:
        """Add the point behind the water where some photons hit the ring of PMTs."""
        for i, a, b in zip(index.tolist(), x.tolist(), y.tolist(), strict=True):
            self.points[i].append((a, b))

    def paths(self, pmt: Tensor, time: Tensor) -> list[Path]:
        """Return the finished paths."""
        for i, corners in enumerate(self.corners):
            if corners[-1] == "refracted":
                corners.append("detected" if pmt[i] >= 0 else "absorbed")
                self.times[i].append(float(time[i]))
        parts = zip(self.points, self.times, self.corners, strict=True)
        return [Path(np.array(points), np.array(times), tuple(corners)) for points, times, corners in parts]
