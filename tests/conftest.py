"""Shared fixtures: small samples that several test files use."""

import numpy as np
import pytest

from prob_reco_school import Detector, Events, simulate, uniform_flashes


@pytest.fixture(scope="session")
def detector() -> Detector:
    return Detector()


@pytest.fixture(scope="session")
def events(detector: Detector) -> Events:
    """20 000 flashes from the prior."""
    return simulate(uniform_flashes(20_000, detector, seed=11), detector, seed=12)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)
