"""The detector: a disc of liquid scintillator, a layer of water and a ring of photosensors."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

__all__ = ["SPEED_OF_LIGHT", "Detector"]

SPEED_OF_LIGHT = 0.299792458  #: in vacuum [m/ns]


@dataclass(frozen=True)
class Detector:
    """The detector and its light. Lengths are in m, times in ns, energies in MeV.

    The detector is flat. Its sizes are close to those of JUNO. A flash makes light at one point of the scintillator.
    The light flies to the sensors through the scintillator and the water.

    Examples
    --------
    >>> detector = Detector()
    >>> detector.n_sensors, round(detector.reflection_radius, 1)
    (64, 15.8)
    """

    radius: float = 17.7  #: radius of the scintillator
    wall: float = 19.4  #: radius of the ring of sensors
    n_sensors: int = 64  #: number of sensors
    coverage: float = 0.75  #: fraction of the ring that is covered by sensors
    light_yield: float = 500.0  #: photons per MeV that a sensor would detect
    n_scintillator: float = 1.49  #: refractive index of the scintillator
    n_water: float = 1.33  #: refractive index of the water
    absorption: float = 77.0  #: absorption length in the scintillator
    scattering: float = 27.0  #: scattering length in the scintillator
    decay: float = 5.0  #: decay time of the scintillation light
    jitter: float = 1.5  #: time resolution of a sensor (standard deviation)

    def __post_init__(self) -> None:
        if not 0 < self.radius < self.wall:
            raise ValueError(f"need 0 < radius < wall, got {self.radius} and {self.wall}")
        if not 0 < self.coverage <= 1 or self.n_sensors < 1:
            raise ValueError("need at least one sensor and a coverage between 0 and 1")

    @property
    def angles(self) -> np.ndarray:
        """Angle of the center of every sensor [rad], shape ``[n_sensors]``."""
        return 2 * np.pi * np.arange(self.n_sensors) / self.n_sensors

    @property
    def sensors(self) -> np.ndarray:
        """Position of every sensor [m], shape ``[n_sensors, 2]``."""
        return self.wall * np.stack([np.cos(self.angles), np.sin(self.angles)], axis=-1)

    @property
    def half_width(self) -> float:
        """Half of the angle that one sensor covers [rad]."""
        return self.coverage * np.pi / self.n_sensors

    @property
    def reflection_radius(self) -> float:
        """Radius beyond which a part of the light of a flash is totally reflected at the water [m]."""
        return self.radius * self.n_water / self.n_scintillator

    @property
    def mean_free_path(self) -> float:
        """Mean distance that a photon flies before it is scattered or absorbed [m]."""
        return 1 / (1 / self.absorption + 1 / self.scattering)

    def with_light(self, factor: float) -> Detector:
        """Return the same detector with ``factor`` times the light."""
        return replace(self, light_yield=self.light_yield * factor)
