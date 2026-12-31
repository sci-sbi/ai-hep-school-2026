"""Reactor antineutrinos, their oscillation, and the backgrounds.

All functions depend on the energy that an event deposits in the scintillator and not on the energy of the antineutrino.
In an inverse beta decay (IBD), the positron deposits the energy of the antineutrino minus 0.782 MeV, where the small
recoil of the neutron is neglected. This energy is called the prompt energy.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .detector import Detector

__all__ = [
    "BASELINE",
    "ENERGY_RANGE",
    "accidental_profile",
    "accidental_spectrum",
    "cosmogenic_spectrum",
    "draw_accidentals",
    "draw_neutrinos",
    "draw_uniform_background",
    "geoneutrino_spectrum",
    "neutrino_spectrum",
    "reactor_spectrum",
    "survival_probability",
    "uniform_background_spectrum",
]

ENERGY_RANGE = (0.8, 9.0)  #: deposited energies in this project [MeV]
BASELINE = 52.5  #: distance between the reactors and the detector [km]
SIN2_THETA13, DM2_31 = 0.022, 253.0  #: the other oscillation parameters, fixed; DM2_31 in 1e-5 eV^2, normal ordering
DEPTH = 0.3  #: the accidental coincidences decrease by a factor e within this distance from the edge [m]
ENERGY_SHIFT = 0.782  #: energy of the antineutrino minus the prompt energy [MeV]
ELECTRON_MASS = 0.511  #: [MeV]
#: Fission fraction and flux ``exp(a + b E + c E^2)`` of 235U, 239Pu, 238U and 241Pu (Eq. 2 of arXiv:0807.3203).
FUEL = (
    (0.58, 0.870, -0.160, -0.0910),
    (0.30, 0.896, -0.239, -0.0981),
    (0.07, 0.976, -0.162, -0.0790),
    (0.05, 0.793, -0.080, -0.1085),
)
#: Gamma lines of the accidental coincidences: energy [MeV] and fraction of the events (40K and 208Tl).
LINES = ((1.46, 0.15), (2.61, 0.25))
LINE_WIDTH = 0.03  #: width given to the lines [MeV], smaller than the resolution and wide enough for a grid of 0.04 MeV
#: End point of the beta spectrum of 9Li [MeV]: decay energy of 13.6 MeV minus the level of 9Be at 2.4 MeV (ENSDF).
COSMOGENIC_END_POINT = 11.2
#: Beta decays of the 238U and 232Th chains: end point [MeV] and fraction of the geoneutrino events (Tables III and V of
#: arXiv:0707.3203).
GEONEUTRINOS = ((3.272, 0.458), (2.269, 0.312), (2.254, 0.200), (2.663, 0.016), (2.069, 0.012))
COSMOGENIC_FRACTION = 0.78  #: 4.3 and 1.2 events per day of cosmogenic isotopes and geoneutrinos (arXiv:2511.14593)

_GRID = np.linspace(*ENERGY_RANGE, 4101)


def _integral(values: np.ndarray, grid: np.ndarray) -> float:
    return float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(grid)))


def _density(shape: Callable[[np.ndarray], np.ndarray], energy: np.ndarray) -> np.ndarray:
    """Return a spectrum as a probability density in the energy range of the project [MeV^-1]."""
    return shape(np.asarray(energy)) / _integral(shape(_GRID), _GRID)


def _cross_section(energy: np.ndarray) -> np.ndarray:
    """Return the cross section of the inverse beta decay in arbitrary units: momentum times energy of the positron."""
    positron = energy - ELECTRON_MASS
    return positron * np.sqrt(np.maximum(positron**2 - ELECTRON_MASS**2, 0))


def _beta_spectrum(kinetic: np.ndarray, end_point: float) -> np.ndarray:
    """Return an allowed beta spectrum without Coulomb correction, in arbitrary units.

    The factors are the momentum and the energy of the electron and the squared energy of the antineutrino.
    """
    inside = np.clip(kinetic, 0, end_point)
    electron = inside + ELECTRON_MASS
    return electron * np.sqrt(electron**2 - ELECTRON_MASS**2) * (end_point - inside) ** 2


def reactor_spectrum(energy: np.ndarray) -> np.ndarray:
    """Return the prompt energy spectrum without oscillation, in arbitrary units.

    The spectrum is the product of the reactor flux and the cross section of the inverse beta decay.
    """
    antineutrino = energy + ENERGY_SHIFT
    flux = sum(f * np.exp(a + b * antineutrino + c * antineutrino**2) for f, a, b, c in FUEL)
    return flux * _cross_section(energy)


def survival_probability(
    energy: np.ndarray, sin2_theta12: float, dm2_21: float, distance: float = BASELINE
) -> np.ndarray:
    """Return the survival probability of the electron antineutrinos.

    Parameters
    ----------
    energy
        Prompt energy [MeV].
    sin2_theta12
        Mixing parameter ``sin^2 theta_12``.
    dm2_21
        Mass splitting in units of 1e-5 eV^2.
    distance
        Baseline, i.e., the distance to the reactors [km].

    Examples
    --------
    >>> float(survival_probability(np.array([2.4]), 0.307, 7.53).round(2)[0])
    0.15
    """
    phase = 1.267e-2 * distance / (np.asarray(energy) + ENERGY_SHIFT)  # times dm2 in 1e-5 eV^2 gives the angle
    s12, c12, s13, c13 = sin2_theta12, 1 - sin2_theta12, SIN2_THETA13, 1 - SIN2_THETA13
    slow = 4 * c13**2 * s12 * c12 * np.sin(dm2_21 * phase) ** 2
    fast = 4 * s13 * c13 * (c12 * np.sin(DM2_31 * phase) ** 2 + s12 * np.sin((DM2_31 - dm2_21) * phase) ** 2)
    return 1 - slow - fast


def neutrino_spectrum(energy: np.ndarray, sin2_theta12: float, dm2_21: float, distance: float = BASELINE) -> np.ndarray:
    """Return the probability density of the prompt energy of the IBD events [MeV^-1]."""

    def shape(e: np.ndarray) -> np.ndarray:
        return reactor_spectrum(e) * survival_probability(e, sin2_theta12, dm2_21, distance)

    return _density(shape, energy)


def accidental_spectrum(energy: np.ndarray) -> np.ndarray:
    """Return the probability density of the prompt energy of the accidental coincidences [MeV^-1].

    The spectrum of the gamma rays from natural radioactivity consists of a falling continuum and two lines.
    """

    def continuum(e: np.ndarray) -> np.ndarray:
        return np.exp(-(e - ENERGY_RANGE[0]) / 0.8) * (e < LINES[-1][0])

    e = np.asarray(energy)
    density = (1 - sum(f for _, f in LINES)) * _density(continuum, e)
    for line, fraction in LINES:
        density += fraction * np.exp(-0.5 * ((e - line) / LINE_WIDTH) ** 2) / (LINE_WIDTH * np.sqrt(2 * np.pi))
    return density


def accidental_profile(radius: np.ndarray, detector: Detector | None = None) -> np.ndarray:
    """Return the ratio of the vertex densities of accidental coincidences and IBD events as a function of the radius.

    The IBD events are uniform in the scintillator, while the accidental coincidences increase toward the edge.
    """
    edge = (detector or Detector()).radius
    grid = np.linspace(0, edge, 4001)
    norm = _integral(2 * grid / edge**2 * np.exp((grid - edge) / DEPTH), grid)
    return np.exp((np.asarray(radius) - edge) / DEPTH) / norm


def cosmogenic_spectrum(energy: np.ndarray) -> np.ndarray:
    """Return the probability density of the prompt energy of the cosmogenic isotopes 9Li and 8He [MeV^-1].

    Their decays with a beta particle and a neutron are approximated by one allowed beta spectrum.
    """
    return _density(lambda e: _beta_spectrum(e, COSMOGENIC_END_POINT), energy)


def geoneutrino_spectrum(energy: np.ndarray) -> np.ndarray:
    """Return the probability density of the prompt energy of the geoneutrinos [MeV^-1].

    The antineutrinos of five beta decays in the 238U and 232Th chains have enough energy for the inverse beta decay.
    """

    def decay(end_point: float) -> Callable[[np.ndarray], np.ndarray]:
        return lambda e: _beta_spectrum(end_point - ENERGY_SHIFT - e, end_point) * _cross_section(e)

    total = sum(fraction for _, fraction in GEONEUTRINOS)
    parts = [fraction / total * _density(decay(end_point), energy) for end_point, fraction in GEONEUTRINOS]
    return np.sum(parts, axis=0)


def uniform_background_spectrum(energy: np.ndarray) -> np.ndarray:
    """Return the probability density of the prompt energy of the uniform background [MeV^-1].

    It consists of the cosmogenic isotopes and the geoneutrinos, which are uniform in the scintillator.
    """
    cosmogenic, geoneutrinos = cosmogenic_spectrum(energy), geoneutrino_spectrum(energy)
    return COSMOGENIC_FRACTION * cosmogenic + (1 - COSMOGENIC_FRACTION) * geoneutrinos


def _draw(density: np.ndarray, grid: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw values from a density on a grid."""
    total = np.cumsum(density)
    return np.interp(rng.random(n) * total[-1], total, grid)


def _around(energy: np.ndarray, r: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Give every event a random angle, and return ``(E, x, y)``."""
    phi = 2 * np.pi * rng.random(len(r))
    return np.stack([energy, r * np.cos(phi), r * np.sin(phi)], axis=-1)


def _uniform_events(density: np.ndarray, n: int, detector: Detector | None, seed: int) -> np.ndarray:
    """Draw energies from a density on ``_GRID`` and vertices that are uniform in the scintillator, shape ``[n, 3]``."""
    rng = np.random.default_rng(seed)
    r = (detector or Detector()).radius * np.sqrt(rng.random(n))
    return _around(_draw(density, _GRID, n, rng), r, rng)


def draw_neutrinos(
    n: int, sin2_theta12: float, dm2_21: float, detector: Detector | None = None, *, seed: int = 0
) -> np.ndarray:
    """Draw prompt energies and vertices ``(E, x, y)`` of IBD events, uniform in the scintillator, shape ``[n, 3]``."""
    return _uniform_events(neutrino_spectrum(_GRID, sin2_theta12, dm2_21), n, detector, seed)


def draw_uniform_background(n: int, detector: Detector | None = None, *, seed: int = 0) -> np.ndarray:
    """Draw prompt energies and vertices ``(E, x, y)`` of cosmogenic isotopes and geoneutrinos, shape ``[n, 3]``."""
    return _uniform_events(uniform_background_spectrum(_GRID), n, detector, seed)


def draw_accidentals(n: int, detector: Detector | None = None, *, seed: int = 0) -> np.ndarray:
    """Draw prompt energies and vertices ``(E, x, y)`` of accidental coincidences near the edge, shape ``[n, 3]``."""
    rng, detector = np.random.default_rng(seed), detector or Detector()
    grid = np.linspace(0, detector.radius, 4001)
    r = _draw(grid * accidental_profile(grid, detector), grid, n, rng)
    return _around(_draw(accidental_spectrum(_GRID), _GRID, n, rng), r, rng)
