"""Detector with a disk of liquid scintillator, a water buffer, and a ring of photomultiplier tubes (PMTs)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

__all__ = ["SPEED_OF_LIGHT", "Detector"]

SPEED_OF_LIGHT = 0.299792458  #: in vacuum [m/ns]


@dataclass(frozen=True)
class Detector:
    """Geometry and optical properties of the detector. Lengths are in m, times in ns, and energies in MeV.

    This is a very simplified, two-dimensional liquid scintillator detector, partly inspired by the JUNO detector. An
    event deposits its energy at a single point, the vertex. The scintillation light propagates through the scintillator
    and the water to the PMTs.

    Examples
    --------
    >>> detector = Detector()
    >>> detector.n_pmts, round(detector.reflection_radius, 1)
    (64, 15.8)
    """

    radius: float = 17.7  #: radius of the scintillator
    pmt_radius: float = 19.4  #: radius of the ring of PMTs
    n_pmts: int = 64  #: number of PMTs
    coverage: float = 0.75  #: photocathode coverage: fraction of the ring that is covered by PMTs
    light_yield: float = 500.0  #: photons per MeV, times the detection efficiency of a PMT
    n_scintillator: float = 1.49  #: refractive index of the scintillator
    n_water: float = 1.33  #: refractive index of the water
    absorption_length: float = 77.0  #: in the scintillator
    scattering_length: float = 27.0  #: in the scintillator (Rayleigh scattering)
    decay_time: float = 5.0  #: decay time of the scintillation light
    time_resolution: float = 1.5  #: of a PMT (standard deviation)

    def __post_init__(self) -> None:
        if not 0 < self.radius < self.pmt_radius:
            raise ValueError(f"need 0 < radius < pmt_radius, got {self.radius} and {self.pmt_radius}")
        if not 0 < self.coverage <= 1 or self.n_pmts < 1:
            raise ValueError("need at least one PMT and a coverage between 0 and 1")

    @property
    def angles(self) -> np.ndarray:
        """Angle of the center of every PMT [rad], shape ``[n_pmts]``."""
        return 2 * np.pi * np.arange(self.n_pmts) / self.n_pmts

    @property
    def pmts(self) -> np.ndarray:
        """Position of every PMT [m], shape ``[n_pmts, 2]``."""
        return self.pmt_radius * np.stack([np.cos(self.angles), np.sin(self.angles)], axis=-1)

    @property
    def half_width(self) -> float:
        """Half of the angle covered by one PMT [rad]."""
        return self.coverage * np.pi / self.n_pmts

    @property
    def reflection_radius(self) -> float:
        """Radius of the vertex beyond which a part of the light is totally reflected at the water [m]."""
        return self.radius * self.n_water / self.n_scintillator

    @property
    def attenuation_length(self) -> float:
        """Mean path of a photon before it is scattered or absorbed [m]."""
        return 1 / (1 / self.absorption_length + 1 / self.scattering_length)

    def with_light_yield(self, factor: float) -> Detector:
        """Return the same detector with ``factor`` times the light yield."""
        return replace(self, light_yield=self.light_yield * factor)
