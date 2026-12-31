"""Probabilistic event reconstruction with simulation-based inference for the project of the lecture.

Typical usage::

    from neutrino_sbi import Detector, Reconstruction, draw_uniform, simulate

    detector = Detector()
    events = simulate(draw_uniform(20_000, detector, seed=1), detector, seed=1)  # training events
    reconstruction = Reconstruction(detector)
    reconstruction.fit(events, epochs=5)  # NPE of the posterior of (E, x, y)
    samples = reconstruction.sample(events[:10], 1000)  # [1000, 10, 3]
"""

import torch

from .classical import ClassicalFit, LightMap
from .detector import Detector
from .drawing import draw_detector, draw_edge, draw_paths, draw_region, draw_truth
from .events import Events, load_events
from .light import Path, follow
from .neutrinos import (
    BASELINE,
    ENERGY_RANGE,
    accidental_profile,
    accidental_spectrum,
    cosmogenic_spectrum,
    draw_accidentals,
    draw_neutrinos,
    draw_uniform_background,
    geoneutrino_spectrum,
    neutrino_spectrum,
    reactor_spectrum,
    survival_probability,
    uniform_background_spectrum,
)
from .npe import NPE, History
from .priors import Box, EventPrior
from .reconstruction import Reconstruction, network_input, rotate
from .simulation import draw_uniform, simulate, simulate_paths
from .style import set_style

__version__ = "0.1.0"

__all__ = [
    "BASELINE",
    "ENERGY_RANGE",
    "NPE",
    "Box",
    "ClassicalFit",
    "Detector",
    "EventPrior",
    "Events",
    "History",
    "LightMap",
    "Path",
    "Reconstruction",
    "accidental_profile",
    "accidental_spectrum",
    "cosmogenic_spectrum",
    "draw_accidentals",
    "draw_detector",
    "draw_edge",
    "draw_neutrinos",
    "draw_paths",
    "draw_region",
    "draw_truth",
    "draw_uniform",
    "draw_uniform_background",
    "follow",
    "geoneutrino_spectrum",
    "load_events",
    "network_input",
    "neutrino_spectrum",
    "reactor_spectrum",
    "rotate",
    "set_style",
    "simulate",
    "simulate_paths",
    "survival_probability",
    "uniform_background_spectrum",
]


def _warm_up() -> None:
    """Initialize the vector math of PyTorch with a single thread.

    Otherwise, the first call with many threads can use a different code path in one thread, with errors of 1e-4.
    """
    x = torch.linspace(0.1, 0.9, 8)
    for function in (torch.sin, torch.cos, torch.sqrt, torch.log, torch.log1p, torch.exp, torch.tanh, torch.atanh):
        function(x)
    torch.atan2(x, x)


_warm_up()
