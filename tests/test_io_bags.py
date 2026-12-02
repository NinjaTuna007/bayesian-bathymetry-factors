import numpy as np
import pytest

from bbf.io import Pass, load_passes, pick, save_passes, stack_pings, thin
from bbf.io.bags import legs_near


def test_legs_near_finds_each_crossing_of_the_circle():
    """A track that crosses the circle twice, and once only clips it: two legs."""
    t = np.arange(0.0, 300.0, 0.1)
    x = np.where(t < 100, -150 + 3 * t, np.where(t < 200, 150 - 3 * (t - 100), -150 + 3 * (t - 200)))
    y = np.where(t < 200, 0.0, 55.0)  # the third sweep runs 55 m off center: clips a radius-60 circle
    poses = np.column_stack([x, y, np.zeros((len(t), 4))])
    legs = legs_near(poses, t, (0.0, 0.0), 30.0, min_length=40.0)
    assert len(legs) == 2
    (a0, a1), (b0, b1) = legs
    assert a0 == pytest.approx(40.0, abs=0.2) and a1 == pytest.approx(60.0, abs=0.2)
    assert b0 == pytest.approx(140.0, abs=0.2) and b1 == pytest.approx(160.0, abs=0.2)
    assert len(legs_near(poses, t, (0.0, 0.0), 60.0, min_length=40.0)) == 3


def _pass(name, n=10, power=True):
    rng = np.random.default_rng(len(name))
    return Pass(name=name, poses=rng.normal(size=(n, 6)), y=rng.gamma(1.0, size=(n, 2, 7)), dr=0.02,
                t=np.arange(n) * 0.05, power=np.full(n, 50.0) if power else None,
                stamp_ns=np.arange(n, dtype=np.int64) * 50_000_000)


def test_save_load_pick_and_thin(tmp_path):
    ps = [_pass("bagA@10-70"), _pass("bagB@5-60", power=False)]
    save_passes(tmp_path / "p.npz", ps)
    back = load_passes(tmp_path / "p.npz")
    assert [p.name for p in back] == [p.name for p in ps]
    for a, b in zip(ps, back):
        np.testing.assert_array_equal(a.poses, b.poses)
        np.testing.assert_allclose(a.y, b.y, rtol=1e-6)  # stored as float32
        np.testing.assert_array_equal(a.stamp_ns, b.stamp_ns)
        assert (a.power is None) == (b.power is None) and a.dr == b.dr
    assert [p.name for p in pick(back, ["bagB", 0])] == ["bagB@5-60", "bagA@10-70"]
    assert pick(back, None) == back
    with pytest.raises(KeyError):
        pick(back, ["bag"])
    th = thin(back[0], 3)
    assert th.n_pings == 4 and np.array_equal(th.stamp_ns, back[0].stamp_ns[::3])


def test_stack_pings_averages_short_stretches_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    n, B = 19, 5
    poses = np.zeros((n, 6))
    poses[:, 0] = np.arange(n) * 0.1
    poses[:, 5] = np.pi - 0.01 + 0.002 * np.arange(n)  # heading across the +-pi wrap
    p = Pass(name="a", poses=poses, y=rng.gamma(2.0, 1.0, (n, 2, B)), dr=0.1, t=np.arange(n) * 0.08,
             power=np.full(n, 50.0), stamp_ns=np.arange(n, dtype=np.int64))
    s = stack_pings(p, 4, looks_per_ping=0.5)
    assert s.n_pings == 4 and s.stack == 4 and s.looks == 2.0 and s.name == "a/s4"
    np.testing.assert_allclose(s.y[1], p.y[4:8].mean(axis=0))
    np.testing.assert_allclose(s.poses[:, 0], [0.15, 0.55, 0.95, 1.35])
    np.testing.assert_allclose(np.cos(s.poses[:, 5]), np.cos(np.pi - 0.01 + 0.002 * (np.arange(4) * 4 + 1.5)), atol=1e-12)
    np.testing.assert_array_equal(s.stamp_ns, [2, 6, 10, 14])
    assert stack_pings(p, 2, looks_per_ping=0.3).looks == 1.0  # never fewer looks than one ping's
    save_passes(tmp_path / "s.npz", [s])
    (b,) = load_passes(tmp_path / "s.npz")
    assert (b.stack, b.looks) == (4, 2.0)
    np.testing.assert_allclose(b.y, s.y, rtol=1e-6)
