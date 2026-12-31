"""Figures of the detector with its PMTs, of the paths of photons, and of posterior regions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge

from .detector import Detector
from .light import Path
from .style import NPE, TRUTH

__all__ = [
    "density_on_grid",
    "draw_detector",
    "draw_edge",
    "draw_paths",
    "draw_region",
    "draw_truth",
    "region_levels",
]

WATER, SCINTILLATOR, OUTLINE = "#dfeaf5", "#f7fbff", "royalblue"  #: fill of the two liquids and the line between them
PHOTON, ABSORBED = "#eb6834", "#52514e"  #: the path of a photon, and of one that is absorbed at its end
#: Marker, color, size and name of what can happen on a path.
CORNERS = {
    "scattered": ("o", "#4a3aa7", 3.5, "Rayleigh scattering"),
    "reflected": ("s", "#1baf7a", 4.3, "Reflection at the water"),
    "flying": ("o", PHOTON, 4.0, ""),
}
CHARGE_MAP = LinearSegmentedColormap.from_list("charge", ["black", "#8a8a8a", "#1bb07a"])


def draw_detector(
    ax: Any,
    detector: Detector | None = None,
    charge: np.ndarray | None = None,
    bar: bool = True,
    brightest: float | None = None,
) -> None:
    """Draw the scintillator, the water and the ring of PMTs.

    Parameters
    ----------
    ax
        Matplotlib axes.
    detector
        The detector (default: ``Detector()``).
    charge
        Charge of each PMT in one event, shape ``[n_pmts]``, which determines the color of the PMTs.
    bar
        Add a color bar for the charges.
    brightest
        Charge at the upper end of the color scale (default: the largest charge of the event). A common value allows the
        comparison of several events.
    """
    detector = detector or Detector()
    ax.add_patch(Circle((0, 0), detector.pmt_radius, fc=WATER, ec="none", zorder=0))
    ax.add_patch(Circle((0, 0), detector.radius, fc=SCINTILLATOR, ec=OUTLINE, lw=1.6, zorder=1))
    if brightest is None:
        brightest = 1 if charge is None else max(1, charge.max())
    scale = Normalize(0, brightest)
    thick, half = 0.055 * detector.pmt_radius, np.degrees(detector.half_width)
    for i, angle in enumerate(np.degrees(detector.angles)):
        color = CHARGE_MAP(scale(charge[i])) if charge is not None else "dimgray"
        pmt = Wedge(
            (0, 0), detector.pmt_radius + thick, angle - half, angle + half, width=thick, fc=color, ec="white", lw=0.4
        )
        ax.add_patch(pmt)
    if charge is not None and bar:
        ax.figure.colorbar(
            ScalarMappable(scale, CHARGE_MAP), ax=ax, label="Charge [detected photons]", fraction=0.046, pad=0.03
        )
    side = 1.1 * detector.pmt_radius
    ax.set(xlim=(-side, side), ylim=(-side, side), xlabel="$x$ [m]", ylabel="$y$ [m]", aspect="equal")


def draw_edge(ax: Any, detector: Detector | None = None, **line: Any) -> None:
    """Draw the edge of the scintillator as a line, for figures that show only a part of the detector."""
    angle = np.linspace(0, 2 * np.pi, 5000)
    x, y = (detector or Detector()).radius * np.stack([np.cos(angle), np.sin(angle)])
    ax.plot(x, y, **({"color": "black", "lw": 1.4, "label": "Edge of the scintillator"} | line))


def draw_truth(ax: Any, x: float, y: float, **marker: Any) -> None:
    """Mark a true value with a golden star."""
    ax.plot(x, y, **({"marker": "*", "ms": 15, "color": TRUTH, "mec": "black", "ls": "none", "zorder": 6} | marker))


def draw_paths(ax: Any, paths: Sequence[Path], legend: bool = True) -> list[Any]:
    """Draw the paths of photons, with markers at the points of scattering and reflection.

    Parameters
    ----------
    ax
        Axes, usually with the detector.
    paths
        The paths, e.g., ``simulate_paths(x, y, 200).paths``. With ``path.until(50)`` for each path, the figure shows
        the photons after 50 ns.
    legend
        Add a legend below the figure.

    Returns
    -------
    list
        The new artists.
    """
    absorbed = [path.points for path in paths if path.corners[-1] == "absorbed"]
    others = [path.points for path in paths if path.corners[-1] != "absorbed"]
    lines = [
        LineCollection(absorbed, colors=ABSORBED, linewidths=0.7, alpha=0.35, zorder=2),
        LineCollection(others, colors=PHOTON, linewidths=1.2, alpha=0.9, zorder=3),
    ]
    for line in lines:
        ax.add_collection(line, autolim=False)
    corners = [corner for path in paths for corner in zip(path.points, path.corners, strict=True)]
    marks = []
    for what, (marker, color, size, _) in CORNERS.items():
        points = np.reshape([point for point, corner in corners if corner == what], (-1, 2))
        marks += ax.plot(*points.T, marker, color=color, ms=size, mew=0, zorder=4)
    if legend:
        handles = [Line2D([], [], color=PHOTON, lw=1.8, label="Photon detected")]
        handles += [Line2D([], [], color=ABSORBED, lw=1.2, alpha=0.6, label="Photon absorbed")]
        handles += [
            Line2D([], [], ls="none", marker=marker, ms=6, mew=0, color=color, label=name)
            for marker, color, _, name in CORNERS.values()
            if name
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)
    return lines + marks


def density_on_grid(samples: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the density of samples ``[n, 2]`` at the points ``x``, ``y`` (Gaussian kernels, Scott's rule)."""
    n = len(samples)
    inverse = np.linalg.inv(np.cov(samples.T) * n ** (-1 / 3))
    points = np.stack([np.ravel(x), np.ravel(y)], axis=-1)
    out = np.empty(len(points))
    for i in range(0, len(points), 1000):
        d = points[i : i + 1000, None] - samples
        out[i : i + 1000] = np.exp(-0.5 * np.einsum("pni,ij,pnj->pn", d, inverse, d)).sum(1)
    return (out * np.sqrt(np.linalg.det(inverse)) / (2 * np.pi * n)).reshape(np.shape(x))


def region_levels(density: np.ndarray, probabilities: Sequence[float] = (0.68, 0.95)) -> np.ndarray:
    """Return the densities whose contours contain the given probabilities, in increasing order."""
    ordered = np.sort(density.ravel())[::-1]
    inside = np.cumsum(ordered) / ordered.sum()
    return np.sort([ordered[np.searchsorted(inside, p)] for p in probabilities])


def draw_region(
    ax: Any,
    samples: np.ndarray,
    color: str = NPE,
    probabilities: Sequence[float] = (0.68, 0.95),
    points: bool = True,
) -> None:
    """Draw posterior samples ``[n, 2]`` and the contours that contain the given probabilities."""
    if points:
        ax.plot(*samples[:2000].T, ls="none", marker=".", ms=2.5, color=color, alpha=0.3, zorder=3)
    some = samples[:4000]
    low, high = np.percentile(some, [0.1, 99.9], axis=0)
    axes = [np.linspace(a - 0.15 * (b - a), b + 0.15 * (b - a), 100) for a, b in zip(low, high, strict=True)]
    x, y = np.meshgrid(*axes)
    density = density_on_grid(some, x, y)
    widths = np.linspace(1.2, 2.4, len(probabilities)) if len(probabilities) > 1 else [2.4]
    ax.contour(x, y, density, levels=region_levels(density, probabilities), colors=color, linewidths=widths, zorder=4)
