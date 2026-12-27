"""Measured charges and first hit times of the PMTs, and the true energy and vertex of simulated events."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

__all__ = ["Events", "load_events"]


@dataclass(frozen=True)
class Events:
    """``N`` events of a detector with ``S`` PMTs.

    ``events[i]`` with a slice or an index array returns a subset of the events.
    """

    charge: np.ndarray  #: number of detected photons in every PMT, shape ``[N, S]``
    first_hit: np.ndarray  #: time of the first hit in every PMT [ns], NaN without a hit, shape ``[N, S]``
    truth: np.ndarray | None = None  #: true ``(E, x, y)`` [MeV, m, m], shape ``[N, 3]``; ``None`` for real events

    def __post_init__(self) -> None:
        if self.charge.ndim != 2 or self.charge.shape != self.first_hit.shape:
            shapes = f"charge {self.charge.shape} and first_hit {self.first_hit.shape}"
            raise ValueError(f"{shapes} must have the shape [N, S]")
        if self.truth is not None and self.truth.shape != (len(self.charge), 3):
            raise ValueError(f"truth must have the shape [{len(self.charge)}, 3], got {self.truth.shape}")

    def __len__(self) -> int:
        return len(self.charge)

    def __getitem__(self, rows: slice | np.ndarray) -> Events:
        return Events(self.charge[rows], self.first_hit[rows], None if self.truth is None else self.truth[rows])

    def _true(self) -> np.ndarray:
        if self.truth is None:
            raise ValueError("the truth of real events is not known")
        return self.truth

    @property
    def energy(self) -> np.ndarray:
        """True deposited energy [MeV]."""
        return self._true()[:, 0]

    @property
    def radius(self) -> np.ndarray:
        """True distance of the vertex from the center [m]."""
        return np.hypot(self._true()[:, 1], self._true()[:, 2])

    def save(self, path: str | PathLike[str]) -> Path:
        """Write the events to a compressed ``.npz`` file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"charge": self.charge.astype(np.int32), "first_hit": self.first_hit.astype(np.float32)}
        if self.truth is not None:
            arrays["truth"] = self.truth.astype(np.float32)
        np.savez_compressed(out, **arrays)  # type: ignore[arg-type]
        return out


def load_events(path: str | PathLike[str], n: int | None = None) -> Events:
    """Read events from a file of :meth:`Events.save`, all of them or the first ``n``."""
    with np.load(path) as data:
        parts = {name: data[name][:n] for name in data.files}
    return Events(parts["charge"], parts["first_hit"], parts.get("truth"))
