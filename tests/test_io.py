import numpy as np

from bbf import mesh as M
from bbf.io import Pass, load_depths, save_depths


def test_pass_shapes_and_local_poses():
    rng = np.random.default_rng(0)
    n, B = 5, 7
    poses = np.column_stack([rng.normal(size=(n, 2)), np.full(n, 56.0), np.zeros((n, 2)), np.linspace(0, 1, n)])
    p = Pass("B", poses, rng.uniform(0, 100, (n, 2, B)), 0.0132, np.arange(n) * 0.1)
    assert (p.n_pings, p.n_bins) == (5, 7)
    np.testing.assert_array_equal(p.log_power(), np.zeros(n))
    np.testing.assert_allclose(p.local_poses((1.0, 2.0))[:, :2], p.poses[:, :2] - [1.0, 2.0])
    np.testing.assert_allclose(p.local_poses((1.0, 2.0))[:, 2:], p.poses[:, 2:])


def test_depths_roundtrip(tmp_path):
    m = M.build(0.0, 10.0, 0.0, 5.0, h=1.0, z_ref=56.4)
    d = np.random.default_rng(0).normal(size=m.n_vertices)
    save_depths(tmp_path / "d.npz", m, d, beta=np.array([1.0, 2.0, 3.0]))
    m2, d2, extra = load_depths(tmp_path / "d.npz")
    assert m2 == m
    np.testing.assert_array_equal(d2, d)
    np.testing.assert_array_equal(extra["beta"], [1.0, 2.0, 3.0])


def test_retime_uses_regular_stamps():
    """Bursty record times: poses sampled at them are moved to the times the stamps imply."""
    from bbf.io import retime
    rng = np.random.default_rng(1)
    n = 200
    stamp = (np.arange(n) * 82_500_000 + 5_000_000_000).astype(np.int64)  # 82.5 ms per ping
    t_true = 3.0 + 0.5 * (stamp - stamp[0]) * 1e-9  # replayed at twice the speed
    t = np.sort(t_true + rng.normal(0, 0.2, n))  # bursty record times
    track = np.column_stack([1.8 * t, 0.1 * t, np.full(n, 56.0), 0.01 * np.sin(t), np.zeros(n), np.full(n, 3.1)])
    t_new, poses = retime(t, stamp, track)
    np.testing.assert_allclose(t_new, t_true, atol=0.05)  # the least-squares line, not the jitter
    np.testing.assert_allclose(poses[:, 0], 1.8 * t_new, atol=1e-9)  # the navigation at the new times
    assert np.all(np.diff(t_new) > 0)
    assert np.abs(poses[:, 5]).max() <= np.pi  # yaw near the wrap stays wrapped
