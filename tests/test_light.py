"""The photons follow the laws of optics, and none of them gets lost."""

import math

import numpy as np
import pytest
import torch

from prob_reco_school import Detector, follow, simulate, simulate_paths
from prob_reco_school.detector import SPEED_OF_LIGHT
from prob_reco_school.light import _scattering_angle, reflection_probability


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_reflection_at_normal_incidence_is_the_textbook_value():
    """Closed form: ((n1 - n2) / (n1 + n2))^2."""
    probability, cos_out = reflection_probability(torch.ones(1), 1.49, 1.33)
    assert probability.item() == pytest.approx(((1.49 - 1.33) / (1.49 + 1.33)) ** 2, rel=1e-4)
    assert cos_out.item() == pytest.approx(1)


def test_the_reflection_follows_the_fresnel_formulas():
    """With the angles a and b on both sides: sin^2(a - b) / sin^2(a + b) and tan^2(a - b) / tan^2(a + b), averaged."""
    a = np.array([0.3, 0.8, 1.0])
    b = np.arcsin(1.49 / 1.33 * np.sin(a))
    expected = 0.5 * ((np.sin(a - b) / np.sin(a + b)) ** 2 + (np.tan(a - b) / np.tan(a + b)) ** 2)
    probability, cos_out = reflection_probability(torch.as_tensor(np.cos(a)), 1.49, 1.33)
    assert probability.numpy() == pytest.approx(expected, rel=1e-6)
    assert cos_out.numpy() == pytest.approx(np.cos(b), rel=1e-6)


def test_a_photon_is_refracted_at_the_water():
    """Snell's law at the edge, for the photons that cross it at once: n1 sin(a) = n2 sin(b)."""
    clear = Detector(absorption_length=1e9, scattering_length=1e9)
    direct = [path.points for path in simulate_paths(12.0, 3.0, 300, clear, seed=9).paths if len(path.points) == 3]
    start, edge, pmt = np.stack(direct, axis=1)
    normal = edge / np.hypot(*edge.T)[:, None]
    before, behind = (step / np.hypot(*step.T)[:, None] for step in (edge - start, pmt - edge))
    sines = [step[:, 0] * normal[:, 1] - step[:, 1] * normal[:, 0] for step in (before, behind)]
    assert len(direct) > 200
    np.testing.assert_allclose(1.49 * sines[0], 1.33 * sines[1], atol=1e-4)


def test_scattered_light_prefers_forward_and_backward():
    """The mean of cos^2 for the density 1 + cos^2 in the plane is (1/2 + 3/8) / (1 + 1/2) = 7/12."""
    angle = _scattering_angle(200_000, torch.zeros(1), generator(4))
    assert (torch.cos(angle) ** 2).mean().item() == pytest.approx(7 / 12, abs=5 * 0.343 / math.sqrt(200_000))


def test_light_beyond_the_critical_angle_is_totally_reflected():
    """Snell's law: the critical angle is arcsin(n2 / n1)."""
    critical = math.asin(1.33 / 1.49)
    angles = torch.tensor([critical - 0.01, critical + 0.01, 1.5])
    probability, _ = reflection_probability(torch.cos(angles), 1.49, 1.33)
    assert probability[0] < 0.8
    assert probability[1:].tolist() == pytest.approx([1, 1])


def test_no_light_is_reflected_between_equal_media():
    probability, cos_out = reflection_probability(torch.linspace(0.1, 1, 10), 1.4, 1.4)
    torch.testing.assert_close(probability, torch.zeros(10), atol=1e-6, rtol=0)
    torch.testing.assert_close(cos_out, torch.linspace(0.1, 1, 10))


def test_light_from_the_center_arrives_after_the_time_of_flight():
    """Without scattering every photon from the center flies along the radius."""
    clear = Detector(absorption_length=1e9, scattering_length=1e9, coverage=1.0)
    x = torch.zeros(20_000)
    arrivals = follow(x, x, clear, generator(1))
    direct = arrivals.time[arrivals.time < 1.01 * arrivals.time.min()]
    expected = (
        clear.radius * clear.n_scintillator + (clear.pmt_radius - clear.radius) * clear.n_water
    ) / SPEED_OF_LIGHT
    assert direct.median().item() == pytest.approx(expected, rel=1e-5)
    assert (arrivals.pmt >= 0).all()  # a ring without gaps and a clear scintillator lose nothing
    assert len(direct) / len(x) == pytest.approx(1 - ((1.49 - 1.33) / 2.82) ** 2, abs=3e-3)


def test_the_trapped_fraction_of_the_light_is_the_geometric_one():
    """From a vertex at the radius r the light meets the edge at the angle arcsin(r sin(a) / R).

    In a clear detector the light beyond the critical angle goes around forever, so it never arrives.
    """
    clear = Detector(absorption_length=1e9, scattering_length=1e12, coverage=1.0)
    r = 16.8
    x = torch.full((100_000,), r)
    arrivals = follow(x, torch.zeros_like(x), clear, generator(2))
    trapped = 1 - 2 / math.pi * math.asin(clear.reflection_radius / r)
    assert (arrivals.pmt < 0).float().mean().item() == pytest.approx(trapped, abs=0.005)


def test_recorded_paths_and_the_fast_code_give_the_same_light():
    """The pictures follow every reflection, the simulation jumps over them. Both must see the same."""
    detector, n = Detector(), 40_000
    x = torch.full((n,), 16.8)
    fast, slow = (follow(x, torch.zeros(n), detector, generator(s), record=r) for s, r in ((3, False), (4, True)))
    seen = [(a.pmt >= 0).float().mean().item() for a in (fast, slow)]
    late = [a.time[a.pmt >= 0].mean().item() for a in (fast, slow)]
    assert seen[0] == pytest.approx(seen[1], abs=4 * math.sqrt(0.5 / n))
    assert late[0] == pytest.approx(late[1], rel=0.03)


def test_paths_start_at_the_vertex_and_end_at_the_pmts():
    arrivals = simulate_paths(10, -5, 50, seed=5)
    for path, pmt in zip(arrivals.paths, arrivals.pmt.tolist(), strict=True):
        assert path.points[0] == pytest.approx([10, -5])
        assert len(path.points) == len(path.times) == len(path.corners)
        assert np.all(np.diff(path.times) >= 0)
        assert (path.corners[-1] == "detected") == (pmt >= 0)


def test_every_corner_of_a_path_lies_where_it_belongs():
    """Reflections and refractions happen at the edge of the scintillator, and scattering happens inside."""
    radius: dict[str, list[float]] = {}
    for path in simulate_paths(16.8, 0, 500, seed=8).paths:
        for point, corner in zip(path.points, path.corners, strict=True):
            radius.setdefault(corner, []).append(float(np.hypot(*point)))
    assert set(radius) == {"emitted", "scattered", "reflected", "refracted", "absorbed", "detected"}
    assert np.allclose(radius["reflected"] + radius["refracted"], 17.7, rtol=1e-4)
    assert np.allclose(radius["detected"], 19.4, rtol=1e-4)
    assert max(radius["scattered"]) < 17.7
    absorbed = np.array(radius["absorbed"])  # in the scintillator, or between two PMTs
    assert np.all((absorbed < 17.7) | (np.abs(absorbed - 19.4) < 2e-3))


def test_a_path_can_be_cut_at_any_time():
    """A photon in flight is where the speed of light in the scintillator brings it."""
    path = simulate_paths(0, 0, 1, seed=1).paths[0]
    early = path.until(10)
    assert early.corners == ("emitted", "flying")
    assert np.hypot(*early.points[-1]) == pytest.approx(10 * SPEED_OF_LIGHT / 1.49)
    assert path.until(path.times[-1]) is path


def test_the_light_yield_falls_where_total_reflection_starts():
    """The detector collects most light just inside the reflection radius (as in the figure of the introduction)."""
    vertices = np.repeat([[2.0, r, 0.0] for r in (0, 15.5, 17.5)], 1000, axis=0)
    light = simulate(vertices, seed=6).charge.sum(axis=1).reshape(3, 1000).mean(axis=1) / 2
    assert light[1] > 1.05 * light[0]
    assert light[1] > 1.05 * light[2]


def test_light_is_trapped_only_near_the_edge():
    """From the center the photons meet the water head on, where 0.3 % are reflected. At 16.8 m 22 % of the light is
    beyond the critical angle. A part of it is scattered or absorbed before it comes to the edge.
    """
    center, edge = (
        np.mean(["reflected" in path.corners for path in simulate_paths(r, 0, 1500, seed=8).paths]) for r in (0.0, 16.8)
    )
    assert center < 0.02
    assert 0.1 < edge < 0.3
