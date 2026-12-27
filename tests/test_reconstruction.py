"""The reconstruction: the rotation of the events, the direct densities and the classical fit."""

import numpy as np
import pytest

from prob_reco_school import ClassicalFit, Detector, Events, LightMap, Reconstruction, network_input, rotate, simulate


@pytest.fixture(scope="module")
def reconstruction(detector: Detector, events: Events) -> Reconstruction:
    """A network that has seen only 20 000 events: good enough to test the tools around it."""
    out = Reconstruction(detector)
    out.fit(events, epochs=8, verbose=False)
    return out


def test_a_rotated_event_gives_the_same_input(detector: Detector, events: Events):
    some = events[slice(0, 200)]
    rolled = Events(np.roll(some.charge, 5, axis=1), np.roll(some.first_hit, 5, axis=1))
    (a, steps_a), (b, steps_b) = network_input(some, detector), network_input(rolled, detector)
    np.testing.assert_allclose(a, b, atol=1e-5)
    np.testing.assert_array_equal((steps_b - steps_a) % 64, 5)


def test_the_center_of_charge_points_to_pmt_zero(detector: Detector, events: Events):
    x, _ = network_input(events[events.radius > 10], detector)
    light = np.expm1(x[:, :64])
    angle = np.arctan2(light @ np.sin(detector.angles), light @ np.cos(detector.angles))
    assert np.abs(angle).max() <= np.pi / 64 + 1e-4


def test_a_full_rotation_brings_a_vertex_back(detector: Detector, rng: np.random.Generator):
    vertices = rng.normal(size=(10, 2))
    np.testing.assert_allclose(rotate(vertices, np.full(10, 64), detector), vertices, atol=1e-12)
    np.testing.assert_allclose(rotate(np.array([[1.0, 0.0]]), np.array([16]), detector), [[0, 1]], atol=1e-12)


def test_the_energy_density_is_the_density_of_the_samples(reconstruction: Reconstruction, events: Events):
    some, step = events[slice(0, 60)], 0.01
    grid = np.arange(0.8 + step / 2, 9, step)
    density = reconstruction.energy_density(some, grid)
    np.testing.assert_allclose(density.sum(axis=1) * step, 1, atol=1e-2)
    mean, samples = density @ grid * step, reconstruction.sample(some, 4000)[..., 0]
    np.testing.assert_allclose(mean, samples.mean(axis=0), atol=5 * samples.std(axis=0).max() / np.sqrt(4000))


def test_the_average_over_the_vertex_agrees_with_samples(reconstruction: Reconstruction, events: Events):
    """The Gauss points against 20 000 random samples of the same posterior."""
    some, step = events[slice(0, 40)], 0.02
    grid = np.arange(0.8 + step / 2, 9, step)

    def function(r: np.ndarray) -> np.ndarray:
        return np.exp((r - 17.7) / 3)

    density = reconstruction.energy_density(some, grid)
    direct = (density * reconstruction.radius_average(some, function, grid)).sum(axis=1) / density.sum(axis=1)
    samples = function(np.hypot(*np.moveaxis(reconstruction.sample(some, 20_000)[..., 1:], -1, 0)))
    difference = np.abs(direct / samples.mean(axis=0) - 1)
    # 49 Gauss points for the wide posteriors of this small training: typically 0.5% off, and up to 3% for single events
    assert np.median(difference) < 0.01
    assert difference.max() < 0.1


def test_real_events_cannot_train(detector: Detector, events: Events):
    real = Events(events.charge[:10], events.first_hit[:10])
    with pytest.raises(ValueError, match="truth"):
        Reconstruction(detector).fit(real, verbose=False)
    with pytest.raises(ValueError, match="truth"):
        LightMap(real, detector)


def test_a_rotated_event_has_the_same_density_at_its_truth(
    reconstruction: Reconstruction, detector: Detector, events: Events
):
    """The detector looks the same in every direction, so an event and its truth may be rotated by five PMTs."""
    some = events[slice(0, 200)]
    truth = np.column_stack([some.energy, rotate(some.truth[:, 1:], np.full(200, 5), detector)])
    rotated = Events(np.roll(some.charge, 5, axis=1), np.roll(some.first_hit, 5, axis=1), truth)
    np.testing.assert_allclose(reconstruction.log_prob(rotated), reconstruction.log_prob(some), atol=2e-3)


@pytest.fixture(scope="module")
def light_map(detector: Detector, events: Events) -> LightMap:
    return LightMap(events, detector)


def test_the_light_map_gives_the_expected_charge(detector: Detector, light_map: LightMap):
    vertex = np.array([8.0, 3.0])
    many = simulate(np.repeat([[4.0, *vertex]], 2000, axis=0), detector, seed=21)
    expected = 4 * light_map.light(vertex)
    assert many.charge.mean(axis=0) == pytest.approx(expected, rel=0.12)
    assert many.charge.sum() / 2000 == pytest.approx(expected.sum(), rel=0.01)


def test_the_time_of_flight_is_the_distance_over_the_speed(detector: Detector, light_map: LightMap):
    time = light_map.time_of_flight(np.array([0.0, 0.0]))
    assert time == pytest.approx(19.4 * 1.49 / 0.299792458)


def test_the_first_hit_comes_earlier_with_more_photons(light_map: LightMap, rng: np.random.Generator):
    """The first of n photons has the smallest of n emission times, each smeared by the PMT."""
    times = rng.exponential(5.0, (4000, 200)) + rng.normal(0, 1.5, (4000, 200))
    expected = np.median(times[:, :40].min(axis=1)) - np.median(times.min(axis=1))
    shift, spread = light_map.residual_time(np.array([0, 40, 200]))
    assert shift[1] - shift[2] == pytest.approx(expected, abs=0.25)
    assert spread[0] == np.inf


def test_the_classical_fit_finds_events_in_the_middle(detector: Detector, light_map: LightMap):
    """The error of the vertex is about 6 cm, and the energy is right within the photon statistics."""
    truth = np.repeat([[4.0, 3.0, -2.0]], 400, axis=0)
    best = ClassicalFit(light_map).fit(simulate(truth, detector, seed=22))
    assert np.median(np.hypot(best[:, 1] - 3, best[:, 2] + 2)) < 0.10
    assert best[:, 0].mean() == pytest.approx(4, rel=0.01)
    assert best[:, 0].std() / 4 == pytest.approx(1 / np.sqrt(4 * 281), rel=0.15)


def test_the_fast_cost_of_the_grid_is_the_plain_one(light_map: LightMap, events: Events):
    fit, some = ClassicalFit(light_map), events[slice(0, 5)]
    fast = fit._cost_on_grid(*fit._prepare(some))
    for i in range(5):
        plain = fit.cost(some[np.array([i])], fit._grid)
        np.testing.assert_allclose(fast[i] - fast[i].min(), plain - plain.min(), rtol=1e-6, atol=1e-4)
