"""The pictures show what the numbers say."""

from collections.abc import Iterator
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Wedge

from prob_reco_school import draw_detector, draw_edge, draw_paths, draw_region, draw_truth, set_style, simulate_paths
from prob_reco_school.drawing import density_on_grid, region_levels


@pytest.fixture
def ax() -> Iterator[Any]:
    """Axes in the style of the project, without a screen."""
    with mpl.rc_context():
        mpl.use("Agg")
        set_style()
        figure, axes = plt.subplots()
        yield axes
        plt.close(figure)


def test_the_contours_of_a_region_hold_their_probabilities(rng: np.random.Generator):
    """A Gaussian holds p inside a circle with the squared radius -2 ln(1 - p). Scott's rule widens it by n^(-1/3)."""
    n, axis = 4000, np.linspace(-5, 5, 201)
    density = density_on_grid(rng.normal(size=(n, 2)), *np.meshgrid(axis, axis))
    outer, inner = region_levels(density, (0.68, 0.95))
    area = [(density > level).sum() * (axis[1] - axis[0]) ** 2 for level in (inner, outer)]
    expected = -2 * np.pi * np.log(1 - np.array([0.68, 0.95])) * (1 + n ** (-1 / 3))
    assert area == pytest.approx(expected, rel=0.06)


def test_the_pmt_with_the_largest_charge_is_the_brightest(ax: Any):
    charge = np.arange(64)[::-1]
    draw_detector(ax, charge=charge)
    green = [patch.get_facecolor()[1] for patch in ax.patches if isinstance(patch, Wedge)]
    assert len(green) == 64
    assert np.all(np.diff(green) <= 0)


def test_every_path_is_drawn_and_every_corner_is_marked(ax: Any):
    paths = simulate_paths(16.8, 0.0, 200, seed=1).paths
    absorbed, detected, scattered, reflected, flying = draw_paths(ax, paths)
    corners = [corner for path in paths for corner in path.corners]
    assert len(absorbed.get_segments()) == corners.count("absorbed") > 0
    assert len(detected.get_segments()) == corners.count("detected") > 0
    assert len(scattered.get_xdata()) == corners.count("scattered") > 0
    assert len(reflected.get_xdata()) == corners.count("reflected") > 0
    assert len(flying.get_xdata()) == 0
    names = [text.get_text() for text in ax.get_legend().get_texts()]
    assert names == ["Photon detected", "Photon absorbed", "Rayleigh scattering", "Reflection at the water"]


def test_photons_in_flight_are_drawn_with_a_dot(ax: Any):
    paths = [path.until(50) for path in simulate_paths(0.0, 0.0, 100, seed=1).paths]
    absorbed, others, _, _, flying = draw_paths(ax, paths, legend=False)
    assert len(absorbed.get_segments()) + len(others.get_segments()) == 100
    assert len(flying.get_xdata()) == [path.corners[-1] for path in paths].count("flying") > 50


def test_a_posterior_is_drawn_with_its_truth_and_the_edge(ax: Any, rng: np.random.Generator):
    draw_region(ax, rng.normal([10, 5], 0.1, (3000, 2)))
    draw_edge(ax)
    draw_truth(ax, 10, 5)
    samples, edge, star = ax.lines
    assert len(ax.collections) == 1  # the contours
    assert len(samples.get_xdata()) == 2000
    assert np.hypot(*edge.get_data()) == pytest.approx(17.7)
    assert star.get_xydata().tolist() == [[10, 5]]
