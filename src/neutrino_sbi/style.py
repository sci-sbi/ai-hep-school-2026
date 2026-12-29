"""Style of all figures, i.e., their sizes, the meaning of the colors, and the settings of matplotlib."""

from __future__ import annotations

import sys
from typing import Any

import matplotlib as mpl

__all__ = [
    "ACCIDENTALS",
    "CENTER",
    "CHANCE",
    "CHANCE_NARROW",
    "COSMOGENIC",
    "DATA",
    "EDGE",
    "EXACT",
    "FIT",
    "GAUSSIAN",
    "GEONEUTRINOS",
    "NEUTRINOS",
    "NPE",
    "OLD",
    "ONE_PANEL",
    "REFLECTION",
    "SIMULATION",
    "SMALL_PANELS",
    "SQUARE",
    "TRUTH",
    "TWO_PANELS",
    "TWO_SQUARES",
    "set_style",
]

# sizes [inch]: a notebook shows 72 pixels per inch, so the text has the same size in every figure
ONE_PANEL = (7.0, 4.5)
SQUARE = (5.8, 5.2)  #: one panel with equal axes, such as a map of the detector
TWO_PANELS = (11.0, 4.5)
TWO_SQUARES = (11.0, 5.8)
SMALL_PANELS = (11.0, 3.4)  #: three or four panels in a row

# one meaning per color
NPE = "royalblue"  #: the posteriors of a network
FIT = "peru"  #: the classical fit, and an analysis with its values in a histogram
GAUSSIAN = "darkgreen"  #: an analysis with a Gaussian detector response
OLD = "gray"  #: a reference, or something before a change
EXACT = "black"  #: an exact result from a formula
TRUTH = "gold"  #: the true values, a star
DATA = "black"  #: what an experiment measures
SIMULATION = "gray"  #: simulated events
NEUTRINOS = "teal"  #: IBD events of reactor antineutrinos
ACCIDENTALS = "firebrick"  #: accidental coincidences
COSMOGENIC = "olive"  #: background of the cosmogenic isotopes 9Li and 8He
GEONEUTRINOS = "mediumpurple"  #: background of the antineutrinos from the Earth
CENTER = "black"  #: events in the center of the detector
EDGE = "indigo"  #: events near its edge
REFLECTION = "#fbe9e7"  #: shaded: vertices with total reflection
CHANCE = "#e4e4e4"  #: shaded: the range of statistical fluctuations
CHANCE_NARROW = "#c6c6c6"  #: shaded: a second, narrower one inside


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
