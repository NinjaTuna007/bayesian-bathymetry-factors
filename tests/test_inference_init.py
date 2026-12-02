import numpy as np
import pytest

from bbf.inference import init as I
from bbf.io import Pass
from bbf.ping.theta import Theta

DR, N_BINS = 0.05, 800


def theta():
    return Theta(noise=1.0, L=0.5, eps=0.01, eta=1.0, zeta=1.0, ell=1.0, log_kappa_mean=0.0, log_kappa_std=1.0)


def synthetic_pass(x0, beta, rng, n=40, z=-5.0):
    """Level pass heading north at x = x0 over the plane d = beta . (x, y, 1), z_ref = 0.

    Intensities: noise (Gam(L), mean 1) before the first echo, 1000x brighter after, plus
    transmit ringing (saturated in the first 0.5 m, then decaying over 5 m) and a few
    bright fish in the water column.
    """
    y_pos = np.linspace(-20, 20, n)
    poses = np.column_stack([np.full(n, x0), y_pos, np.full(n, z), np.zeros((n, 3))])
    r = np.arange(N_BINS) * DR
    y = np.zeros((n, 2, N_BINS))
    for t in range(n):
        depth_below = beta[0] * x0 + beta[1] * y_pos[t] + beta[2] + z  # height of the sonar above the plane
        for c in (0, 1):
            mean = np.where(r < depth_below, 1.0, 1000.0)
            mean = mean + 300.0 * np.exp(-r / 5.0)  # transmit ringing decaying over metres, as on port
            mean = np.where(r < 0.5, 1e4, mean)
            vals = rng.gamma(0.5, mean / 0.5)
            fish = rng.random(N_BINS) < 0.002
            y[t, c] = np.where(fish, 1e5, vals)
    return Pass(name=f"x{x0}", poses=poses, y=y, dr=DR, t=np.arange(n) * 0.1)


def test_first_echo_skips_ringing_and_fish():
    rng = np.random.default_rng(0)
    beta = np.array([0.0, 0.0, 20.0])
    ps = synthetic_pass(0.0, beta, rng)
    r0 = I.first_echo(ps, theta())
    assert np.isfinite(r0).all()
    # a fish just before the echo, or dark speckle at its onset, moves a few ping-sides by a
    # block or two; the plane fit is robust to that
    block = theta().block * DR
    err = np.abs(r0 - 15.0)
    assert np.mean(err <= 1.5 * block) >= 0.95
    assert err.max() <= 3 * block
    assert np.median(r0) == pytest.approx(15.0, abs=0.5 * block)


def test_start_depths_through_first_echoes():
    rng = np.random.default_rng(1)
    beta = np.array([0.05, -0.03, 20.0])
    passes = [synthetic_pass(x0, beta, rng) for x0 in (-10.0, 10.0)]
    mesh = I.mesh_for_passes(passes, h=1.0, buffer=5.0)
    assert mesh.z_ref == pytest.approx(-5.0)
    pts = np.concatenate([I.first_echo_points(p, I.first_echo(p, theta())) for p in passes])
    from bbf.prior import Prior
    ox, oy = mesh.origin
    prior = Prior(mesh, 5.0, 2.0, mu_beta=np.array([0.0, 0.0, 15.0]), Sigma_beta=np.diag([0.01, 0.01, 25.0]))
    d0 = I.depths_from_points(mesh, pts, prior)
    # under the tracks the start is the plane, in local coordinates and measured from z_ref = -5
    v = mesh.vertices
    plane = beta[0] * (v[:, 0] + ox) + beta[1] * (v[:, 1] + oy) + beta[2] - 5.0
    under = (np.min(np.abs(v[:, 0, None] + ox - np.array([-10.0, 10.0])), axis=1) < 0.5) & (np.abs(v[:, 1] + oy) < 18.0)
    assert under.sum() > 30
    err = d0[under] - plane[under]
    assert np.median(np.abs(err)) < 0.15 and np.abs(err).max() < 0.5


def test_first_echo_ignores_the_other_sides_leak():
    """Starboard sees a bank at 12 m, port the floor at 15 m; port's channel carries starboard's echo 34 dB down."""
    rng = np.random.default_rng(3)
    n = 40
    poses = np.column_stack([np.zeros(n), np.linspace(-20, 20, n), np.full(n, -5.0), np.zeros((n, 3))])
    r = np.arange(N_BINS) * DR
    stbd = np.where(r < 12.0, 1.0, 1e5)
    port = np.where(r < 15.0, 1.0, 1000.0) + 10 ** -3.4 * stbd
    y = np.stack([[rng.gamma(0.5, m / 0.5) for m in (port, stbd)] for _ in range(n)])
    r0 = I.first_echo(Pass(name="leak", poses=poses, y=y, dr=DR, t=np.arange(n) * 0.1), theta())
    block = theta().block * DR
    assert np.median(r0[:, 1]) == pytest.approx(12.0, abs=block)
    assert np.median(r0[:, 0]) == pytest.approx(15.0, abs=block)  # not the leak at 12 m


def test_start_points_take_the_later_side():
    """The up-slope side's echo is the bank's nearest point; the later one bounds the depth below the sonar."""
    ps = Pass(name="p", poses=np.array([[1.0, 2.0, -5.0, 0, 0, 0]]), y=np.ones((1, 2, 4)), dr=DR, t=np.zeros(1))
    pts = I.first_echo_points(ps, np.array([[15.0, 12.0]]))
    np.testing.assert_allclose(pts, [[1.0, 2.0, -20.0]])


def test_far_edge_finds_where_the_seabed_ends_for_good():
    rng = np.random.default_rng(1)
    n, z = 30, -5.0
    r = np.arange(N_BINS) * DR
    poses = np.column_stack([np.zeros(n), np.linspace(-20, 20, n), np.full(n, z), np.zeros((n, 3))])
    th = Theta(noise=1.0, L=5.0, eps=0.0, eta=1.0, zeta=1.0, ell=1.0, log_kappa_mean=0.0, log_kappa_std=1.0,
               beta0=np.radians([45.0, 45.0]), omega=np.radians([1e3, 1e3]), alpha=0.0)
    D = 10.0
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.clip(D / r, 0, 1)
        flat = np.where(r > D, s**2 / np.sqrt(1 - s**2) / r**3, 0.0)  # a level seabed with a flat beam, no gain
    edge = 25.0
    y = np.zeros((n, 2, N_BINS))
    for t in range(n):
        for c in (0, 1):
            mean = np.where(r < D, 1e-12, 1e9 * flat)
            if c == 1:
                mean = np.where(r >= edge, mean * np.exp(-5.0), mean)  # starboard: reverberation past the shore
                mean = np.where((r >= 15.0) & (r < 17.0), mean * np.exp(-5.0), mean)  # and a shadow with seabed behind
            y[t, c] = rng.gamma(5.0, np.maximum(mean, 1e-300) / 5.0)
    ps = Pass(name="edge", poses=poses, y=y, dr=DR, t=np.arange(n) * 0.1)
    r0 = np.full((n, 2), D)
    e = I.far_edge(ps, th, r0)
    assert np.isnan(e[:, 0]).all()  # port fades with the grazing angle only
    assert np.all(np.abs(e[:, 1] - edge) < 1.0)  # the shadow at 15-17 m is no edge: the seabed comes back


def test_first_echo_points_follow_the_pitch_of_the_ping_plane():
    from bbf.ping import geometry as G

    pitch, yaw, r = np.radians(6.0), np.radians(30.0), 17.0
    ps = Pass(name="p", poses=np.array([[1.0, 2.0, -5.0, np.radians(3.0), pitch, yaw]]), y=np.ones((1, 2, 4)), dr=DR, t=np.zeros(1))
    pt = I.first_echo_points(ps, np.array([[r, 12.0]]))[0]
    v = pt - ps.poses[0, :3]
    np.testing.assert_allclose(np.linalg.norm(v), r)
    R = np.asarray(G.pose_frame(ps.poses[0])[1])
    assert abs(v @ R[:, 0]) < 1e-9  # in the ping plane, whose normal is the sonar's x axis
    np.testing.assert_allclose(-v[2], r * np.cos(pitch))  # the plane's steepest way down
    np.testing.assert_allclose(v[:2], r * np.sin(pitch) * np.array([np.sin(yaw), np.cos(yaw)]), atol=1e-9)  # ahead, nose up
    level = Pass(name="l", poses=np.array([[1.0, 2.0, -5.0, 0, 0, yaw]]), y=np.ones((1, 2, 4)), dr=DR, t=np.zeros(1))
    np.testing.assert_allclose(I.first_echo_points(level, np.array([[r, 12.0]]))[0], [1.0, 2.0, -5.0 - r])
