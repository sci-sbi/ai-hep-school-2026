"""The simulator makes events that can be repeated, stored and trusted."""

from collections.abc import Callable

import numpy as np
import pytest

from prob_reco_school import Detector, Events, draw_uniform, load_events, simulate


def test_the_same_seed_gives_the_same_events():
    truth = draw_uniform(50, seed=1)
    a, b, c = simulate(truth, seed=2), simulate(truth, seed=2), simulate(truth, seed=3)
    np.testing.assert_array_equal(a.charge, b.charge)
    np.testing.assert_array_equal(a.first_hit, b.first_hit)
    assert np.any(a.charge != c.charge)


def test_a_pmt_without_a_hit_has_no_time(events: Events):
    np.testing.assert_array_equal(np.isnan(events.first_hit), events.charge == 0)


def test_the_charge_is_a_poisson_number():
    """The photons are independent and their number is Poisson, so mean and variance of every charge are equal."""
    events = simulate(np.repeat([[3.0, 6.0, 2.0]], 4000, axis=0), seed=4)
    ratio = events.charge.var(axis=0, ddof=1) / events.charge.mean(axis=0)
    assert ratio.mean() == pytest.approx(1, abs=5 * np.sqrt(2 / 4000 / 64))


def test_the_light_grows_with_the_energy_and_the_light_yield():
    center = np.zeros((2000, 2))
    one, two = (simulate(np.column_stack([np.full(2000, e), center]), seed=5).charge.sum() for e in (2.0, 4.0))
    less = simulate(
        np.column_stack([np.full(2000, 2.0), center]), Detector().with_light_yield(0.5), seed=5
    ).charge.sum()
    assert two / one == pytest.approx(2, rel=0.01)
    assert less / one == pytest.approx(0.5, rel=0.01)


def test_a_rotated_vertex_gives_a_rotated_event():
    """The detector looks the same after a rotation by one PMT: the mean charges follow the vertex."""
    detector, step = Detector(), 2 * np.pi / 64
    a = simulate(np.repeat([[5.0, 12.0, 0.0]], 1000, axis=0), detector, seed=6)
    b = simulate(np.repeat([[5.0, 12.0 * np.cos(step), 12.0 * np.sin(step)]], 1000, axis=0), detector, seed=7)
    mean, rotated = a.charge.mean(axis=0), np.roll(b.charge.mean(axis=0), -1)
    assert np.all(np.abs(mean - rotated) < 5 * np.sqrt((mean + rotated) / 1000))


def test_vertices_and_their_light_may_use_the_same_seed():
    """Notebooks write ``simulate(draw_uniform(n, seed=1), seed=1)``: the light must not follow the drawn vertices."""
    level, pull = [], []
    for seed in range(300):
        truth = draw_uniform(1, seed=seed)
        same, other = (int(simulate(truth, seed=k).charge.sum()) for k in (seed, seed + 1000))
        level.append((truth[0, 1] ** 2 + truth[0, 2] ** 2) / 17.7**2)
        pull.append((same - other) / np.sqrt(same + other))
    assert abs(np.corrcoef(level, pull)[0, 1]) < 4 / np.sqrt(300)


def test_uniform_vertices_fill_the_disc():
    """The squared radius of a uniform disc is uniform."""
    truth = draw_uniform(50_000, seed=8)
    level = (truth[:, 1] ** 2 + truth[:, 2] ** 2) / 17.7**2
    assert np.histogram(level, 10, (0, 1))[0] == pytest.approx(5000, abs=350)
    assert truth[:, 0].min() >= 0.8
    assert truth[:, 0].max() <= 9.0


def test_a_vertex_outside_the_scintillator_is_refused():
    with pytest.raises(ValueError, match="inside the scintillator"):
        simulate(np.array([[2.0, 18.0, 0.0]]))


def test_events_survive_a_file(tmp_path, events: Events):
    path = events[slice(0, 100)].save(tmp_path / "some" / "events.npz")
    again = load_events(path, 60)
    np.testing.assert_array_equal(again.charge, events.charge[:60])
    np.testing.assert_array_equal(again.first_hit, events.first_hit[:60])
    assert again.truth == pytest.approx(events.truth[:60])


def test_real_events_have_no_truth(events: Events):
    real = Events(events.charge[:3], events.first_hit[:3])
    with pytest.raises(ValueError, match="not known"):
        _ = real.energy


@pytest.mark.parametrize(
    ("build", "reason"),
    [
        (lambda: Detector(radius=20.0), "radius < pmt_radius"),
        (lambda: Detector(coverage=1.5), "coverage between 0 and 1"),
        (lambda: Events(np.zeros(64), np.zeros(64)), "must have the shape"),
        (lambda: Events(np.zeros((2, 64)), np.zeros((2, 64)), np.zeros((3, 3))), "truth must have the shape"),
    ],
)
def test_a_wrong_input_is_refused_with_its_reason(build: Callable[[], object], reason: str):
    with pytest.raises(ValueError, match=reason):
        build()
