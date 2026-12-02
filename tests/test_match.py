import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bbf import mesh as M
from bbf import ping as P
from bbf.ping.render import unit_intensity_footprint

DEPTH, SONAR_Z = 20.0, -5.0
N_BINS, DR = 400, 0.1
LEVEL = jnp.array([0.0, 0.3, SONAR_Z, 0.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def scene():
    m = M.build(-45.0, 45.0, -10.0, 10.0, h=1.0, origin=(0.0, 0.0))
    v = m.vertices
    d = jnp.asarray(DEPTH - 1.5 * np.sin(v[:, 0] / 6) * np.cos(v[:, 1] / 5))
    xi = jnp.asarray(0.5 * np.cos(v[:, 0] / 4) * np.sin(v[:, 1] / 3 + 1.0))
    th = P.Theta(noise=1e-7, L=0.6, eps=0.02, eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0, log_kappa_std=1.0)
    return m, d, xi, th, P.u_grid(N_BINS, DR, du=0.02)


@pytest.mark.parametrize("side", [0, 1])
def test_field_scales_the_render(scene, side):
    r"""A constant :math:`\xi` multiplies :math:`S` by :math:`e^\xi`; a varying one weights each sample by its own ground."""
    m, d, xi, th, u = scene
    # compiled once each: op by op the render compiles every op
    render = jax.jit(lambda d, x: P.unit_intensity(m, d, LEVEL, side, th, u, N_BINS, DR, x))
    weights = jax.jit(lambda d, x: P.sample_weights(m, d, LEVEL, side, th, u, DR, x))
    S0 = np.asarray(jax.jit(lambda d: P.unit_intensity(m, d, LEVEL, side, th, u, N_BINS, DR))(d))
    Sc = np.asarray(render(d, jnp.full(m.n_vertices, 0.7)))
    np.testing.assert_allclose(Sc, np.exp(0.7) * S0, rtol=1e-12)
    w, r, q = jax.jit(lambda d: P.sample_weights(m, d, LEVEL, side, th, u, DR))(d)
    wx, _, _ = weights(d, xi)
    np.testing.assert_allclose(wx, w * np.exp(np.asarray(M.interpolate(m, xi, q))), rtol=1e-12)
    Sx = np.asarray(render(d, xi))
    np.testing.assert_allclose(Sx, np.asarray(P.split_into_bins(r, wx, N_BINS, DR)), rtol=1e-12)
    lit = S0 > 1e-3 * S0.max()
    ratio = np.log(Sx[lit] / S0[lit])
    assert ratio.min() < -0.2 and ratio.max() > 0.2 and np.abs(ratio).max() <= 0.5 + 1e-9


def test_field_gradient_matches_finite_differences(scene):
    m, d, xi, th, u = scene
    wgt = jnp.asarray(np.random.default_rng(0).uniform(0.5, 1.5, N_BINS))

    @jax.jit
    def f(x):
        return jnp.sum(wgt * jnp.log(P.unit_intensity(m, d, LEVEL, 1, th, u, N_BINS, DR, x) + 1e-9))

    g = np.asarray(jax.jit(jax.grad(f))(xi))
    v = m.vertices
    for k in range(3):
        dx = jnp.asarray(np.sin(v[:, 0] / (3 + k)) * np.cos(v[:, 1] / 4 + k))
        h = 1e-6
        fd = float(f(xi + h * dx) - f(xi - h * dx)) / (2 * h)
        assert g @ np.asarray(dx) == pytest.approx(fd, rel=1e-6)


def test_footprints_follow_the_ground(scene):
    """On a level seabed the footprint of bin b lies outboard at the ground range of its slant range."""
    m, _, _, th, u = scene
    d = jnp.full(m.n_vertices, DEPTH)
    out = [jax.jit(lambda d, side=side: unit_intensity_footprint(m, d, LEVEL, side, th, u, N_BINS, DR))(d) for side in (0, 1)]
    S, fp = np.stack([np.asarray(o[0]) for o in out])[None], np.stack([np.asarray(o[1]) for o in out])[None]
    assert fp.shape == (1, 2, N_BINS, 2)
    np.testing.assert_allclose(S[0, 1], np.asarray(jax.jit(lambda d: P.unit_intensity(m, d, LEVEL, 1, th, u, N_BINS, DR))(d)), rtol=1e-12)
    alt = DEPTH + SONAR_Z
    b = np.arange(N_BINS)
    echo = b * DR > alt + 1.0
    ground = np.sqrt(np.maximum((b * DR) ** 2 - alt**2, 0.0))
    assert np.isnan(fp[0, :, b * DR < alt - 2 * DR]).all()  # water column
    np.testing.assert_allclose(fp[0, 1, echo, 0], ground[echo], atol=0.1)  # starboard is +x at zero yaw
    np.testing.assert_allclose(fp[0, 0, echo, 0], -ground[echo], atol=0.1)
    np.testing.assert_allclose(fp[0, :, echo, 1], 0.3, atol=1e-9)
