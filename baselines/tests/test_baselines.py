"""Fast checks that need no Chrono sim:  python3 -m pytest baselines/tests -q"""

import math

import numpy as np

from baselines.common import load_yaml
from baselines.control.mpc import MPC
from baselines.models.base import nominal_A, twist_to_wheel, wheel_to_twist
from baselines.models.dob import DOBModel
from baselines.models.slip_ls import fit
from baselines.paths.reference import circle, figure8, s_curve
from baselines.terrain.maps import kphi_at, load_map

MAP = "scripts/maps/band_map_seed_42.csv"


def test_wheel_twist_round_trip():
    tw = np.array([0.2, 0.1])
    assert np.allclose(wheel_to_twist(twist_to_wheel(tw)), tw)


def test_paths_lengths_and_laps():
    c = circle((0, 0), 2.0, laps=2)
    assert abs(c.length - 2 * 2 * math.pi * 2.0) < 0.05
    assert c.lap_index(c.lap_length * 1.5) == 1
    f = figure8((0, 0), 1.0, laps=2)            # one figure-8 = 2 laps
    assert abs(f.length - 2 * 2 * math.pi * 1.0) < 0.05
    s = s_curve((0, 0), 6.0, 0.75, 2.5, laps=2)  # one closed loop = 2 laps
    assert abs(s.lap_length * 2 - s.length) < 0.05
    assert np.hypot(*(s.xy[0] - s.xy[-1])) < 0.02  # closed


def test_closest_point_signed_cte():
    c = circle((0, 0), 2.0, laps=1)              # starts at (0, -2) heading +x, CCW
    s, cte, h = c.closest_point((0.0, -1.9), s_hint=0.0)
    assert abs(s) < 0.02 and abs(cte - 0.1) < 1e-3   # inside the circle = left of a CCW path


def test_slip_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    A_true = nominal_A() * np.array([[0.8, 0.9], [0.6, 0.6]])
    phi = rng.uniform(0.2, 1.0, size=(400, 2))
    A, diag = fit(phi, phi @ A_true[0] + 1e-4 * rng.normal(size=400),
                  phi, phi @ A_true[1] + 1e-4 * rng.normal(size=400))
    assert np.allclose(A, A_true, atol=1e-3)
    assert diag["effective_track_width"] > 0.56


def test_dob_converges_to_constant_disturbance():
    m = DOBModel(alpha=2.0)
    u = np.array([0.6, 0.7])
    d = np.array([-0.03, 0.02])
    y = nominal_A() @ u + d
    for _ in range(100):
        m.update(y, u, u, 0.1)
    assert np.allclose(m.b, d, atol=1e-4)


def test_map_lookup_matches_csv():
    m = load_map(MAP)
    data = np.loadtxt(m.path, delimiter=",")
    idx = np.random.default_rng(1).integers(0, len(data), 50)
    assert np.allclose(kphi_at(m, data[idx, 0], data[idx, 1]), data[idx, 2])
    c = m.meta["center"]
    assert kphi_at(m, c[0], c[1]) == m.kphi.min()   # softest at the band center


def test_mpc_tracks_circle_on_kinematic_plant():
    """Closed loop with a no-slip kinematic plant: B0 MPC should track within a few cm."""
    cfg = load_yaml("baselines/configs/mpc.yaml")
    mpc = MPC(cfg)
    path = circle((0, 0), 2.24, laps=1)
    x = np.array(path.start_pose())
    A, b = nominal_A(), np.zeros(2)
    s, u_prev, errs = 0.0, np.zeros(2), []
    for _ in range(300):
        s, cte, _ = path.closest_point(x[:2], s_hint=s)
        errs.append(cte)
        poses, twists = path.ref_window(s, cfg["horizon"], cfg["dt"], cfg["v_ref"])
        u, _, stats = mpc.solve(x, poses, twists, A, b, u_prev)
        assert stats["solve_ok"]
        v, w = A @ u
        ym = x[2] + 0.5 * cfg["dt"] * w
        x = x + cfg["dt"] * np.array([v * math.cos(ym), v * math.sin(ym), w])
        u_prev = u
    assert np.max(np.abs(errs[20:])) < 0.03
    assert s > 0.8 * cfg["v_ref"] * 30.0
