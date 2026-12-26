"""Probabilistic event reconstruction with simulation-based inference: the tools of a one-week team project.

The way through the project::

    from prob_reco_school import Detector, Reconstruction, simulate, uniform_flashes

    detector = Detector()
    events = simulate(uniform_flashes(20_000, detector, seed=1), detector, seed=1)  # simulated examples
    reconstruction = Reconstruction(detector)
    reconstruction.fit(events, epochs=5)  # NPE learns the posterior of (E, x, y)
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
    background_profile,
    background_spectrum,
    draw_background,
    draw_neutrinos,
    neutrino_spectrum,
    reactor_spectrum,
    survival_probability,
)
from .npe import NPE, History
from .priors import Box, FlashPrior
from .reconstruction import Reconstruction, network_input, turn
from .simulation import simulate, simulate_paths, uniform_flashes
from .style import set_style

__version__ = "0.1.0"

__all__ = [
    "BASELINE",
    "ENERGY_RANGE",
    "NPE",
    "Box",
    "ClassicalFit",
    "Detector",
    "Events",
    "FlashPrior",
    "History",
    "LightMap",
    "Path",
    "Reconstruction",
    "background_profile",
    "background_spectrum",
    "draw_background",
    "draw_detector",
    "draw_edge",
    "draw_neutrinos",
    "draw_paths",
    "draw_region",
    "draw_truth",
    "follow",
    "load_events",
    "network_input",
    "neutrino_spectrum",
    "reactor_spectrum",
    "set_style",
    "simulate",
    "simulate_paths",
    "survival_probability",
    "turn",
    "uniform_flashes",
]


def _warm_up() -> None:
    """Use the vector math of PyTorch once with one thread.

    The first call with many threads can otherwise give one thread a different code path, with errors of 1e-4.
    """
    x = torch.linspace(0.1, 0.9, 8)
    for function in (torch.sin, torch.cos, torch.sqrt, torch.log, torch.log1p, torch.exp, torch.tanh, torch.atanh):
        function(x)
    torch.atan2(x, x)


_warm_up()
