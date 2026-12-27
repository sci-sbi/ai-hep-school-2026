"""The spectra and the oscillation have the known limits."""

import numpy as np
import pytest

from neutrino_sbi import (
    ENERGY_RANGE,
    Detector,
    background_profile,
    background_spectrum,
    cosmogenic_spectrum,
    draw_background,
    draw_neutrinos,
    draw_uniform_background,
    geoneutrino_spectrum,
    neutrino_spectrum,
    reactor_spectrum,
    survival_probability,
    uniform_background_spectrum,
)

GRID = np.linspace(*ENERGY_RANGE, 20_001)
STEP = GRID[1] - GRID[0]


DENSITIES = {
    "neutrinos": lambda e: neutrino_spectrum(e, 0.307, 7.53),
    "background": background_spectrum,
    "cosmogenic": cosmogenic_spectrum,
    "geoneutrinos": geoneutrino_spectrum,
    "uniform background": uniform_background_spectrum,
}


@pytest.mark.parametrize("density", DENSITIES.values(), ids=DENSITIES)
def test_spectra_are_densities(density):
    values = density(GRID)
    assert values.min() >= 0
    assert (values.sum() - 0.5 * (values[0] + values[-1])) * STEP == pytest.approx(1, abs=1e-3)


def test_the_reactor_spectrum_is_the_published_one():
    """Eq. 2 times Eq. 3 of arXiv:0807.3203, evaluated without this package, relative to an antineutrino of 4 MeV."""
    antineutrino = np.array([4.0, 2.5, 5.5, 7.0])
    values = reactor_spectrum(antineutrino - 0.782)
    assert values[1:] / values[0] == pytest.approx([0.5870, 0.5090, 0.1318], abs=2e-4)


def test_no_event_below_the_threshold():
    """The positron at rest and an electron give 1.022 MeV."""
    assert reactor_spectrum(np.array([0.9, 1.021])).tolist() == [0, 0]
    assert reactor_spectrum(np.array([1.03]))[0] > 0


def test_survival_at_no_distance_and_far_away():
    """At the reactor nothing has oscillated. Far away the average is 1 - c13^4 sin^2(2 t12) / 2 - sin^2(2 t13) / 2."""
    assert survival_probability(GRID, 0.307, 7.53, distance=0) == pytest.approx(1)
    far = survival_probability(np.linspace(3, 6, 200_001), 0.307, 7.53, distance=2e5).mean()
    s13 = 0.022
    expected = 1 - (1 - s13) ** 2 * 2 * 0.307 * 0.693 - 2 * s13 * (1 - s13)
    assert far == pytest.approx(expected, abs=2e-3)


def test_the_first_minimum_is_where_the_phase_is_a_right_angle():
    """1.267 dm2 L / E = pi / 2 with dm2 = 7.53e-5 eV^2 and L = 52.5 km. The fast part is left out."""
    antineutrino = 1.267 * 7.53e-5 * 52.5e3 / (np.pi / 2)
    energy = np.linspace(1.5, 4, 25_001)
    fast = survival_probability(energy, 0.0, 7.53) - 1  # with theta_12 = 0 only the fast part is left
    lowest = energy[(survival_probability(energy, 0.307, 7.53) - fast).argmin()]
    assert lowest == pytest.approx(antineutrino - 0.782, abs=0.15)


def test_the_background_profile_is_relative_to_a_uniform_one():
    detector = Detector()
    r = np.linspace(0, detector.radius, 200_001)
    weight = 2 * r / detector.radius**2 * (r[1] - r[0])
    assert (weight * background_profile(r, detector)).sum() == pytest.approx(1, abs=1e-3)
    ratio = background_profile(np.array([17.0, 17.6])) @ np.array([-1, 1]) / background_profile(np.array([17.0]))[0]
    assert ratio == pytest.approx(np.e - 1)  # a factor e in 0.6 m


def test_the_cosmogenic_spectrum_is_a_beta_spectrum():
    """Fermi's shape p E (Q - T)^2 with Q = 11.2 MeV, evaluated without this package, relative to T = 5 MeV."""
    values = cosmogenic_spectrum(np.array([5.0, 1.0, 3.0, 8.5]))
    assert values[1:] / values[0] == pytest.approx([0.1923, 0.7055, 0.5084], abs=2e-4)


def test_the_geoneutrinos_end_with_the_antineutrinos_of_bismuth():
    """The largest end point is 3.272 MeV (214Bi), and the smallest energy is the threshold of the reaction."""
    assert geoneutrino_spectrum(np.array([0.9, 1.02, 2.50, 5.0])).tolist() == [0, 0, 0, 0]
    assert np.all(geoneutrino_spectrum(np.array([1.05, 1.3, 2.0, 2.45])) > 0)


def test_the_share_of_the_geoneutrinos_in_the_uniform_background():
    """Above 2.5 MeV there are only cosmogenic isotopes, with 4.3 of the 5.5 events per day."""
    high = np.array([3.0, 6.0])
    assert uniform_background_spectrum(high) / cosmogenic_spectrum(high) == pytest.approx(4.3 / 5.5, abs=0.005)


def test_drawn_neutrinos_follow_their_spectrum():
    events = draw_neutrinos(200_000, 0.307, 7.53, seed=1)
    edges = np.linspace(1.2, 7.2, 13)
    counts = np.histogram(events[:, 0], edges)[0]
    center = np.linspace(1.2, 7.2, 12_001)
    density = neutrino_spectrum(center, 0.307, 7.53)
    expected = np.array([density[i * 1000 : (i + 1) * 1000].mean() for i in range(12)]) * 0.5 * 200_000
    assert np.all(np.abs(counts - expected) < 5 * np.sqrt(expected))
    assert (np.hypot(events[:, 1], events[:, 2]) ** 2).mean() == pytest.approx(17.7**2 / 2, rel=0.01)


def test_drawn_background_is_close_to_the_edge():
    """In a depth of 0.6 m from the edge lie about 1 - 1/e of the events (a little more, the ring is widest there)."""
    events = draw_background(100_000, seed=2)
    depth = 17.7 - np.hypot(events[:, 1], events[:, 2])
    assert (depth < 0.6).mean() == pytest.approx(1 - 1 / np.e, abs=0.02)
    assert ((events[:, 0] > 2.5) & (events[:, 0] < 2.7)).mean() == pytest.approx(0.27, abs=0.02)


def test_the_drawn_uniform_background_is_uniform_and_follows_its_spectrum():
    events = draw_uniform_background(200_000, seed=3)
    edges = np.linspace(1, 9, 9)
    fine = np.linspace(1, 9, 8001)
    density = uniform_background_spectrum(fine)
    expected = np.array([density[i * 1000 : (i + 1) * 1000].mean() for i in range(8)]) * 200_000
    counts = np.histogram(events[:, 0], edges)[0]
    assert np.all(np.abs(counts - expected) < 5 * np.sqrt(expected))
    assert (np.hypot(events[:, 1], events[:, 2]) ** 2).mean() == pytest.approx(17.7**2 / 2, rel=0.01)


@pytest.mark.parametrize("step", [0.01, 0.04])
def test_a_coarse_grid_holds_the_lines(step):
    """A sum over a grid of 0.04 MeV, as in the analysis, keeps the whole background."""
    grid = np.arange(ENERGY_RANGE[0] + step / 2, ENERGY_RANGE[1], step)
    assert background_spectrum(grid).sum() * step == pytest.approx(1, abs=2e-3)
