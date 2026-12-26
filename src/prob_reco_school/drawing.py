"""Pictures: the style of all plots, the detector with its sensors, the ways of photons and posterior regions."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge

from .detector import Detector
from .light import Path

__all__ = [
    "BACKGROUND",
    "CLASSICAL",
    "NPE_COLOR",
    "TRUTH",
    "density_on_grid",
    "draw_detector",
    "draw_paths",
    "draw_region",
    "draw_truth",
    "region_levels",
    "set_style",
]

NPE_COLOR = "royalblue"  #: NPE, in every plot
CLASSICAL = "peru"  #: the classical fit
BACKGROUND = "firebrick"  #: background events
TRUTH = "gold"  #: the true values (a star)
PATH_COLORS = {"direct": "royalblue", "reflected": "firebrick", "scattered": "gray", "absorbed": "lightgray"}
CHARGE_MAP = LinearSegmentedColormap.from_list("charge", ["black", "#8a8a8a", "#1bb07a"])


def set_style() -> None:
    """Set the style of all plots: ticks inside on four sides, no grid, DejaVu Sans, sharp in a notebook."""
    settings: dict[str, Any] = {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.linewidth": 1.25,
        "axes.grid": False,
        "legend.fontsize": 10,
        "lines.linewidth": 2,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "xtick.top": True,
        "ytick.right": True,
    }
    for axis in ("xtick", "ytick"):
        settings |= {f"{axis}.direction": "in", f"{axis}.minor.visible": True, f"{axis}.labelsize": 12}
        settings |= {f"{axis}.major.size": 6, f"{axis}.minor.size": 3.5, f"{axis}.major.width": 1.25}
    mpl.rcParams.update(settings)  # type: ignore[arg-type]
    if "ipykernel" in sys.modules:  # in a notebook: twice as many pixels, the same size
        from matplotlib_inline.backend_inline import set_matplotlib_formats

        set_matplotlib_formats("retina")


def draw_detector(
    ax: Any, detector: Detector | None = None, charge: np.ndarray | None = None, bar: bool = True
) -> None:
    """Draw the scintillator, the water and the ring of sensors.

    Parameters
    ----------
    ax
        Matplotlib axes.
    detector
        The detector (default: ``Detector()``).
    charge
        Photons in every sensor of one event, shape ``[n_sensors]``. They color the sensors.
    bar
        Add a color bar for the charges.
    """
    detector = detector or Detector()
    ax.add_patch(Circle((0, 0), detector.wall, fc="#dfeaf5", ec="none", zorder=0))
    ax.add_patch(Circle((0, 0), detector.radius, fc="#f7fbff", ec=NPE_COLOR, lw=1.6, zorder=1))
    scale = Normalize(0, max(1, charge.max()) if charge is not None else 1)
    thick, half = 0.055 * detector.wall, np.degrees(detector.half_width)
    for i, angle in enumerate(np.degrees(detector.angles)):
        color = CHARGE_MAP(scale(charge[i])) if charge is not None else "dimgray"
        sensor = Wedge(
            (0, 0), detector.wall + thick, angle - half, angle + half, width=thick, fc=color, ec="white", lw=0.4
        )
        ax.add_patch(sensor)
    if charge is not None and bar:
        ax.figure.colorbar(
            ScalarMappable(scale, CHARGE_MAP), ax=ax, label="Photons in the sensor", fraction=0.046, pad=0.03
        )
    side = 1.1 * detector.wall
    ax.set(xlim=(-side, side), ylim=(-side, side), xlabel="$x$ [m]", ylabel="$y$ [m]", aspect="equal")


def draw_truth(ax: Any, x: float, y: float, **marker: Any) -> None:
    """Mark a true value with a golden star."""
    ax.plot(x, y, **({"marker": "*", "ms": 15, "color": TRUTH, "mec": "black", "ls": "none", "zorder": 6} | marker))


def draw_paths(ax: Any, paths: Sequence[Path], legend: bool = True) -> None:
    """Draw the ways of photons, colored by what happened to them."""
    for path in paths:
        ax.plot(*path.points.T, color=PATH_COLORS[path.fate], lw=0.8, alpha=0.8, zorder=3)
    if legend:
        names = {
            "direct": "Straight",
            "reflected": "Totally reflected",
            "scattered": "Scattered",
            "absorbed": "Absorbed",
        }
        lines = [Line2D([], [], color=PATH_COLORS[k], lw=2, label=v) for k, v in names.items()]
        ax.legend(
            handles=lines, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=4, frameon=False, handlelength=1.2
        )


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
    """Return the densities whose contours hold the given probabilities, in increasing order."""
    ordered = np.sort(density.ravel())[::-1]
    inside = np.cumsum(ordered) / ordered.sum()
    return np.sort([ordered[np.searchsorted(inside, p)] for p in probabilities])


def draw_region(
    ax: Any,
    samples: np.ndarray,
    color: str = NPE_COLOR,
    probabilities: Sequence[float] = (0.68, 0.95),
    points: bool = True,
) -> None:
    """Draw posterior samples ``[n, 2]`` and the contours that hold the given probabilities."""
    if points:
        ax.plot(*samples[:2000].T, ls="none", marker=".", ms=2.5, color=color, alpha=0.3, zorder=3)
    some = samples[:4000]
    low, high = np.percentile(some, [0.1, 99.9], axis=0)
    axes = [np.linspace(a - 0.15 * (b - a), b + 0.15 * (b - a), 100) for a, b in zip(low, high, strict=True)]
    x, y = np.meshgrid(*axes)
    density = density_on_grid(some, x, y)
    widths = np.linspace(1.2, 2.4, len(probabilities)) if len(probabilities) > 1 else [2.4]
    ax.contour(x, y, density, levels=region_levels(density, probabilities), colors=color, linewidths=widths, zorder=4)
