import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import gamma as gamma_dist

from bbf import mesh as M
from bbf.ping import factor as F
from bbf.ping import render as Rn
from bbf.ping.theta import PORT, STARBOARD, Theta

DEPTH, SONAR_Z = 20.0, -5.0
N_BINS, DR = 800, 0.05


def make_theta(eps=0.02, noise=1e-7, L=1.0, std=1.0):
    return Theta(noise=noise, L=L, eps=eps, eta=1e-3, zeta=1e-3, ell=1.0,
                 log_kappa_mean=0.0, log_kappa_std=std, gain_db=[[0.0, 0.1, 2.0], [0.0, 0.05, 3.0]])


def simulate(theta, side, S, u, rng):
    """Bins drawn from the mixture at :math:`u = \\log\\kappa`."""
    I_bar, I_sp = (np.asarray(a) for a in F.predicted(jnp.asarray(S), u, theta, side, DR))
    spike = rng.random(S.shape) < theta.at(side).eps
    main = gamma_dist.rvs(theta.L, scale=I_bar / theta.L, random_state=rng)
    return np.where(spike, gamma_dist.rvs(1.0, scale=I_sp, random_state=rng), main)


_COMPILED = {}


def compiled(theta, side):
    """(`F.log_ping_side`, `F.mode`) of one theta and side, compiled once: op by op every call compiles the Newton loop."""
    key = (id(theta), side)
    if key not in _COMPILED:  # theta is kept in the entry, so its id stays its own
        _COMPILED[key] = (theta, jax.jit(lambda y, S, use: F.log_ping_side(theta, side, DR, y, S, use)),
                          jax.jit(lambda y, S, use: F.mode(theta, side, DR, y, S, use)))
    return _COMPILED[key][1:]


def quadrature(theta, side, y, S, use=None):
    """Reference: :math:`\\log \\int e^{F(u)} du` on a fine grid around the mode."""
    use = np.ones(S.shape, bool) if use is None else use
    Fu, _, _ = F._objective(theta, side, DR, jnp.asarray(y), jnp.asarray(S), jnp.asarray(use))
    u_hat, H = compiled(theta, side)[1](jnp.asarray(y), jnp.asarray(S), jnp.asarray(use))
    sd = 1 / math.sqrt(float(H))
    grid = float(u_hat) + np.linspace(-12, 12, 4001) * sd
    vals = np.asarray(jax.jit(jax.vmap(Fu))(jnp.asarray(grid)))
    return float(np.logaddexp.reduce(vals)) + math.log(grid[1] - grid[0])


def fake_S(rng):
    """A plausible unit-intensity profile: water column, then a decaying seabed echo with texture."""
    r = np.arange(N_BINS) * DR
    S = np.where(r > 15, 1e-4 * (15 / np.maximum(r, 15)) ** 3, 0.0)
    return S * np.exp(0.3 * rng.standard_normal(N_BINS))


def test_log_mixture_matches_scipy():
    rng = np.random.default_rng(0)
    y, I_bar = rng.gamma(1.0, 2.0, 50), rng.uniform(0.5, 3, 50)
    I_sp = I_bar + rng.uniform(1, 10, 50)
    L, eps = 0.7, 0.05
    ref = np.log((1 - eps) * gamma_dist.pdf(y, L, scale=I_bar / L) + eps * gamma_dist.pdf(y, 1.0, scale=I_sp))
    np.testing.assert_allclose(F.log_mixture(jnp.asarray(y), jnp.asarray(I_bar), jnp.asarray(I_sp), L, eps),
                               ref, rtol=1e-10)


@pytest.mark.parametrize("eps,noise,seabed_only", [(1e-12, 1e-12, True), (0.02, 1e-7, False)])
def test_laplace_matches_quadrature(eps, noise, seabed_only):
    """Pure gamma on the seabed bins (the conjugate-like case), then the full mixture with noise."""
    rng = np.random.default_rng(1)
    th = make_theta(eps=eps, noise=noise)
    S = fake_S(rng)
    use = S > 0 if seabed_only else np.ones(N_BINS, bool)
    for side, u_true in ((PORT, 0.4), (STARBOARD, -0.7)):
        y = simulate(th, side, S, u_true, rng)
        lap_f, mode_f = compiled(th, side)
        lap = float(lap_f(jnp.asarray(y), jnp.asarray(S), jnp.asarray(use)))
        assert lap == pytest.approx(quadrature(th, side, y, S, use), abs=0.02)
        u_hat, H = mode_f(jnp.asarray(y), jnp.asarray(S), jnp.asarray(use))
        assert float(u_hat) == pytest.approx(u_true, abs=4 / math.sqrt(float(H)))


def test_mode_has_implicit_derivative():
    """:math:`\\partial \\hat u / \\partial S` from the Newton step equals re-optimising at a perturbed S."""
    rng = np.random.default_rng(2)
    th = make_theta()
    S = fake_S(rng)
    y = jnp.asarray(simulate(th, PORT, S, 0.3, rng))
    use = jnp.ones(N_BINS, bool)
    dS = jnp.asarray(S * rng.uniform(-0.5, 0.5, N_BINS))

    @jax.jit
    def u_of(t):
        return F.mode(th, PORT, DR, y, jnp.asarray(S) + t * dS, use)[0]

    _, jv = jax.jit(lambda t: jax.jvp(u_of, (t,), (1.0,)))(0.0)
    eps = 1e-5
    assert float(jv) == pytest.approx(float((u_of(eps) - u_of(-eps)) / (2 * eps)), rel=1e-4)


def test_use_mask_and_nonpositive_bins_are_left_out():
    rng = np.random.default_rng(3)
    th = make_theta()
    S = fake_S(rng)
    y = simulate(th, STARBOARD, S, 0.0, rng)
    use = rng.random(N_BINS) < 0.7
    lap = compiled(th, STARBOARD)[0]
    masked = float(lap(jnp.asarray(y), jnp.asarray(S), jnp.asarray(use)))
    y2 = np.where(use, y, -1.0)  # same bins removed by y <= 0 instead
    assert masked == pytest.approx(float(lap(jnp.asarray(y2), jnp.asarray(S), jnp.ones(N_BINS, bool))))


@pytest.fixture(scope="module")
def scene():
    m = M.build(-50.0, 50.0, -50.0, 50.0, h=1.0, origin=(0.0, 0.0))
    v = m.vertices
    bump = 3.0 * np.exp(-((v[:, 0] - 12) ** 2 + (v[:, 1] - 1) ** 2) / (2 * 4.0**2))
    d_true = DEPTH - bump + 0.02 * v[:, 0]
    return m, jnp.asarray(d_true)


POSE = jnp.array([0.0, 0.0, SONAR_Z, 0.01, 0.02, 0.05])
U = Rn.u_grid(N_BINS, DR, du=0.01)


def simulate_ping(m, d, th, rng):
    y = []
    for side in (PORT, STARBOARD):
        S = np.asarray(jax.jit(lambda d, side=side: Rn.unit_intensity(m, d, POSE, side, th, U, N_BINS, DR))(d))
        y.append(simulate(th, side, S, rng.normal(0.0, 0.5), rng))
    return np.stack(y)


def ping_factor(m, d, y, th):
    r"""Log ping factor :math:`\log p(y_t \mid d, x_t)` of `POSE`, summed over port and starboard."""
    return sum(F.log_ping_side(th, side, DR, y[side], Rn.unit_intensity(m, d, POSE, side, th, U, N_BINS, DR))
               for side in (PORT, STARBOARD))


def test_factor_gradient_matches_finite_differences(scene):
    m, d = scene
    th = make_theta()
    y = jnp.asarray(simulate_ping(m, d, th, np.random.default_rng(4)))
    v = m.vertices
    dd = jnp.asarray(np.sin(v[:, 0] / 4) * np.cos(v[:, 1] / 6))

    @jax.jit
    def f(t):
        return ping_factor(m, d + t * dd, y, th)

    _, jv = jax.jvp(f, (0.0,), (1.0,))
    eps = 1e-6
    assert float(jv) == pytest.approx(float((f(eps) - f(-eps)) / (2 * eps)), rel=1e-3)


def test_factor_peaks_at_true_depths(scene):
    """Along random smooth directions, the factor is largest near the depths that made the data."""
    m, d = scene
    th = make_theta()
    rng = np.random.default_rng(5)
    y = jnp.asarray(simulate_ping(m, d, th, rng))
    v = m.vertices
    f = jax.jit(lambda dd: ping_factor(m, dd, y, th))
    ts = np.linspace(-1, 1, 21)
    for k in range(3):
        a, b = rng.uniform(3, 8, 2)
        delta = 0.5 * np.sin(v[:, 0] / a + k) * np.cos(v[:, 1] / b)  # up to 0.5 m
        vals = [float(f(d + t * jnp.asarray(delta))) for t in ts]
        assert abs(ts[int(np.argmax(vals))]) <= 0.2


def test_mode_curvature_is_floored_at_the_prior():
    """Where the data say nothing about u (no echo predicted), the Laplace curvature is the prior's, not ~0."""
    th = make_theta(std=0.7)
    rng = np.random.default_rng(11)
    S = np.zeros(N_BINS)
    y = simulate(th, 0, S, 0.0, rng)
    _, H = F.mode(th, 0, DR, jnp.asarray(y), jnp.asarray(S), jnp.ones(N_BINS, bool))
    assert float(H) >= 1 / 0.7**2 - 1e-9


def test_offset_equals_scaling_the_unit_intensity():
    r"""A known prior shift :math:`o` (e.g. log transmit power) is the same model as :math:`S e^{o}`: same evidence, :math:`\hat u` shifted by :math:`o`."""
    th = make_theta(std=0.8)
    rng = np.random.default_rng(5)
    S = fake_S(rng)
    o = math.log(0.2)
    y = simulate(th, 0, S * math.exp(o), 0.3, rng)
    args = (th, 0, DR, jnp.asarray(y))
    use = jnp.ones(N_BINS, bool)
    v_off, u_off = F.laplace_ping_side(*args, jnp.asarray(S), use, offset=o)
    v_scl, u_scl = F.laplace_ping_side(*args, jnp.asarray(S * math.exp(o)), use)
    assert float(v_off) == pytest.approx(float(v_scl), abs=1e-6)
    assert float(u_off) == pytest.approx(float(u_scl) + o, abs=1e-6)


def test_mode_from_a_grid_does_not_depend_on_the_start():
    """With many spikes F(u) has a shoulder beside its peak; the grid finds the peak from any start."""
    th = Theta(noise=1e-7, L=13.0, eps=0.5, eta=1e-2, zeta=1e-3, ell=1.0, log_kappa_mean=0.0, log_kappa_std=1.5,
               gain_db=np.zeros((2, 3)))
    rng = np.random.default_rng(3)
    S = fake_S(rng)
    y = simulate(th, 0, S, 0.4, rng)
    args = (th, 0, DR, jnp.asarray(y), jnp.asarray(S), jnp.ones(N_BINS, bool))
    Fu = F._objective(*args)[0]
    from_grid = jax.jit(lambda u0: F.mode(*args, u0=u0, grid=49)[0])  # compiled once for the three starts
    from_start = jax.jit(lambda u0: F.mode(*args, u0=u0)[0])
    grid = [float(from_grid(jnp.asarray(u0))) for u0 in (-4.0, 0.0, 5.0)]
    assert max(grid) - min(grid) < 1e-6
    assert grid[0] == pytest.approx(0.4, abs=0.1)
    for u0 in (-4.0, 0.0, 5.0):  # never worse than the mode found from that start alone
        assert float(Fu(grid[0])) >= float(Fu(from_start(jnp.asarray(u0)))) - 1e-6


def test_temper_scales_the_bins_and_not_the_prior():
    th = make_theta(std=0.8)
    rng = np.random.default_rng(8)
    S = fake_S(rng)
    y = simulate(th, 0, S, 0.3, rng)
    args = (th, 0, DR, jnp.asarray(y), jnp.asarray(S), jnp.ones(N_BINS, bool))
    full, half = F._objective(*args)[0], F._objective(*args, temper=0.5)[0]
    u, m = 0.3, th.at(0).log_kappa_mean
    assert float(half(u) - half(m)) == pytest.approx(0.5 * float(full(u) - full(m)) - 0.25 * ((u - m) / 0.8) ** 2,
                                                     rel=1e-9)


def test_model_error_gives_the_ping_factor_the_shape_L_ping():
    r"""`Theta.model_sd` :math:`s`: the ping factor's main component has shape :math:`L / (1 + L s^2)` (`Theta.L_ping`).

    :math:`F(u)` against the mixture written out with scipy at that shape, and the Laplace term and mode against a
    theta that carries the reduced shape as its :math:`L` and no model error; the labels' shape stays :math:`L`."""
    from bbf.ping import shadow as Sh
    s, L = 0.5, 2.5
    th = Theta(noise=1e-7, L=L, eps=0.05, eta=1e-3, zeta=1e-3, ell=1.0, log_kappa_mean=0.0, log_kappa_std=0.8,
               gain_db=[[0.0, 0.1, 2.0], [0.0, 0.05, 3.0]], model_sd=s)
    assert th.L_ping == pytest.approx(L / (1 + L * s**2), rel=1e-15) and th.L_ping < L
    assert Theta(**{**th.__dict__, "model_sd": 0.0}).L_ping == L
    reduced = Theta(**{**th.__dict__, "L": th.L_ping, "model_sd": 0.0})
    rng = np.random.default_rng(12)
    S = fake_S(rng)
    y = simulate(reduced, STARBOARD, S, 0.3, rng)
    use = np.ones(N_BINS, bool)
    use[:50] = False
    Fu, _, _ = F._objective(th, STARBOARD, DR, jnp.asarray(y), jnp.asarray(S), jnp.asarray(use), temper=0.7)
    st = th.at(STARBOARD)
    for u in (-0.5, 0.3, 1.0):
        I_bar, I_sp = (np.asarray(a) for a in F.predicted(jnp.asarray(S), u, th, STARBOARD, DR))
        mix = np.log((1 - st.eps) * gamma_dist.pdf(y, th.L_ping, scale=I_bar / th.L_ping)
                     + st.eps * gamma_dist.pdf(y, 1.0, scale=I_sp))
        prior = -0.5 * (u / 0.8) ** 2 - math.log(0.8) - 0.5 * math.log(2 * math.pi)
        assert float(Fu(u)) == pytest.approx(0.7 * mix[use].sum() + prior, rel=1e-10)
    args = (STARBOARD, DR, jnp.asarray(y), jnp.asarray(S), jnp.asarray(use))
    v1, u1 = F.laplace_ping_side(th, *args)
    v2, u2 = F.laplace_ping_side(reduced, *args)
    assert float(v1) == pytest.approx(float(v2), rel=1e-12) and float(u1) == pytest.approx(float(u2), abs=1e-12)
    v0, _ = F.laplace_ping_side(Theta(**{**th.__dict__, "model_sd": 0.0}), *args)
    assert abs(float(v0) - float(v1)) > 1.0  # the shape matters
    # the labels keep L: their threshold is the speckle's
    assert Sh.threshold(th) == Sh.threshold(Theta(**{**th.__dict__, "model_sd": 0.0})) != Sh.threshold(reduced)
