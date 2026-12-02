import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from bbf import mesh as M
from bbf import ping as P
from bbf import prior as PR
from bbf.inference import objective as O
from bbf.ping import factor as F
from bbf.ping.horizon import Horizon, horizon_term, scored_blocks

DEPTH, SONAR_Z = 20.0, -5.0
N_BINS, DR = 400, 0.1


def straight_pass(x0, n=6):
    y = np.linspace(-3, 3, n)
    return np.column_stack([np.full(n, x0), y, np.full(n, SONAR_Z), np.zeros(n), np.zeros(n), np.zeros(n)])


@pytest.fixture(scope="module")
def problem():
    m = M.build(-45.0, 45.0, -10.0, 10.0, h=1.0, origin=(0.0, 0.0))
    v = m.vertices
    d_true = jnp.asarray(DEPTH - 3.0 * np.exp(-((v[:, 0] - 2) ** 2 + v[:, 1] ** 2) / (2 * 4.0**2)))
    th = P.Theta(noise=1e-7, L=0.6, eps=0.02, eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0, log_kappa_std=1.0)
    u = P.u_grid(N_BINS, DR, du=0.05)
    rng = np.random.default_rng(0)
    poses, ys, labels = [], [], []
    for x0 in (-6.0, 6.0):
        pp = straight_pass(x0)
        S = np.asarray(P.unit_intensities(m, d_true, pp, th, u, N_BINS, DR))
        y = rng.gamma(th.L, (S + 1e-7) / th.L)
        poses.append(pp)
        ys.append(y)
        labels.append(np.stack([[P.block_labels(y[t, c], th, c, DR) for c in (0, 1)] for t in range(len(pp))]))
    prior = PR.Prior(m, 5.0, 2.0, mu_beta=np.array([0.0, 0.0, DEPTH]), Sigma_beta=np.diag([0.01, 0.01, 25.0]))
    pb = O.Problem(mesh=m, prior=prior, theta=th, poses=poses, y=ys, labels=labels, u=u, dr=DR, chunk=4)
    d0 = d_true + 0.3 * jnp.asarray(np.sin(v[:, 0] / 5))
    return pb, d0, np.array([0.0, 0.0, DEPTH])


@pytest.fixture(scope="module")
def problem_h(problem):
    """The problem with its labels scored by the horizon factor, on the blocks `scored_blocks` picks (as `loop.infer`)."""
    import dataclasses
    pb, d0, beta = problem
    use = scored_blocks(pb.labels, None, None, pb.theta.block * pb.dr)
    return dataclasses.replace(pb, horizon=Horizon(use=use)), d0, beta


def direct(pb, d, uses, xi=None):
    """The ping factor written out ping-side by ping-side (mapped over the pings), with no chunking.

    uses: `pb.uses()`, taken outside any trace.
    """
    total = 0.0
    for p in range(2):
        S = P.unit_intensities(pb.mesh, d, pb.poses[p], pb.theta, pb.u, pb.n_bins, pb.dr, xi)
        for c in (0, 1):
            one = jax.vmap(lambda y, s, use, c=c: P.log_ping_side(pb.theta, c, pb.dr, y, s, use))
            total = total + one(jnp.asarray(pb.y[p][:, c]), S[:, c], jnp.asarray(uses[p][:, c])).sum()
    return total


def test_value_and_grad_match_direct_composition(problem, problem_h):
    """Value and gradient are the prior's, the ping factor's and the horizon factor's, each composed directly."""
    pb, d0, beta = problem
    pbh = problem_h[0]
    assert sum(int(h.sum()) for h in pbh.horizon.use) > 0
    value, (gd, gb), details = O.value_and_grad(pbh, d0, beta)
    hz_val, hz_grad, A, W = horizon_term(pb.mesh, d0, pb.poses, pb.labels, pb.theta, pb.u, pb.dr, pbh.horizon)
    prior = pb.prior.log_density(np.asarray(d0), beta)
    assert details["horizon_value"] == pytest.approx(hz_val, rel=1e-12)
    # data value and gradient by plain reverse mode through the whole render and ping factor, compiled as one
    uses = pb.uses()
    v_direct, g_direct = jax.jit(jax.value_and_grad(lambda d: direct(pb, d, uses)))(d0)
    g_direct = np.asarray(g_direct)
    assert value == pytest.approx(prior + float(v_direct) + hz_val, rel=1e-10)
    assert value == pytest.approx(O.value(pbh, d0, beta), rel=1e-12)
    gd_prior, gb_prior = pb.prior.grad(np.asarray(d0), beta)
    np.testing.assert_allclose(gd - gd_prior - hz_grad, g_direct, rtol=1e-6, atol=1e-6 * np.abs(g_direct).max())
    np.testing.assert_allclose(details["grad_d_data"], g_direct, rtol=1e-6, atol=1e-6 * np.abs(g_direct).max())
    np.testing.assert_allclose(gb, gb_prior)
    assert np.abs(hz_grad).max() > 0
    assert details["u"][0].shape == (6, 2)
    A1, W1 = details["horizon"]
    np.testing.assert_allclose((A1.T @ sp.diags(W1) @ A1).toarray(), (A.T @ sp.diags(W) @ A).toarray())
    # without the horizon factor the labels are not scored: the value drops exactly its term
    v0, (g0, _), det0 = O.value_and_grad(pb, d0, beta, F=O.data_term(pbh))  # the same data term, compiled once
    assert det0["horizon"] is None and det0["horizon_value"] == 0.0
    assert value - v0 == pytest.approx(hz_val, abs=1e-8 * abs(value))
    np.testing.assert_allclose(gd - g0, hz_grad, atol=1e-8 * np.abs(g0).max())


def test_render_field_defaults_to_zero(problem):
    r"""The render at :math:`\xi = 0` is the default one, and a uniform :math:`\xi = c` scales every bin by :math:`e^c`."""
    pb, d0, _ = problem
    S0 = O.render(pb, d0)
    Sz = O.render(pb, d0, xi=np.zeros(pb.mesh.n_vertices))
    Sc = O.render(pb, d0, np.full(pb.mesh.n_vertices, 0.7))
    ref = np.asarray(P.unit_intensities(pb.mesh, d0, pb.poses[0], pb.theta, pb.u, pb.n_bins, pb.dr))
    np.testing.assert_allclose(S0[0], ref, rtol=1e-10, atol=1e-300)
    for a, b, c in zip(S0, Sz, Sc, strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-300)
        np.testing.assert_allclose(c, np.exp(0.7) * a, rtol=1e-9, atol=1e-300)
    S1, fp = O.render_footprints(pb, d0)
    for a, b, q in zip(S0, S1, fp, strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-300)
        assert q.shape == a.shape + (2,)
        assert np.all(np.isfinite(q[a > 0])) and np.all(np.isnan(q[a == 0]))


# The objective's switches: temper :math:`\tau`, the ping factor's model error `Theta.model_sd` and the grid of starts
# of the log-kappa modes. Four cases in which each switch takes both values (a two-level orthogonal array): every case
# compiles a data term of its own, so the full factorial would double the time for no new path.
SWITCHES = [(1.0, 0.0, 0), (0.5, 0.5, 0), (1.0, 0.5, 5), (0.5, 0.0, 5)]
_SWITCHED = {}


def switched(pb, temper, model_sd, mode_grid):
    """The problem with these switches; one problem (and one theta) per case, so its compiled data term is shared."""
    import dataclasses
    key = (id(pb), temper, model_sd, mode_grid)
    if key not in _SWITCHED:
        th = dataclasses.replace(pb.theta, model_sd=model_sd) if model_sd else pb.theta
        _SWITCHED[key] = (pb, dataclasses.replace(pb, theta=th, temper=temper, mode_grid=mode_grid))
    return _SWITCHED[key][1]


@functools.cache
def _ping_factor_vg(theta, temper, mode_grid, dr):
    r"""Reference: :math:`\sum` over ping-sides of `laplace_ping_side`, mapped over the pings, and its gradient in S; compiled
    once per case. Arguments (y, S, uses) per pass."""
    def total(S, y, uses):
        out = 0.0
        for yp, Sp, up in zip(y, S, uses):
            for c in (0, 1):
                one = jax.vmap(lambda yy, ss, uu, c=c: F.laplace_ping_side(theta, c, dr, yy, ss, uu, temper=temper,
                                                                         grid=mode_grid)[0])
                out = out + one(yp[:, c], Sp[:, c], up[:, c]).sum()
        return out
    return jax.jit(jax.value_and_grad(total))


@pytest.mark.parametrize("temper,model_sd,mode_grid", SWITCHES)
def test_data_term_under_the_switches_matches_each_ping_side(problem, temper, model_sd, mode_grid):
    r"""The data term's value and :math:`\nabla_S` against `laplace_ping_side` summed ping-side by ping-side with the same
    temper, shape and grid; its gradient in d is :math:`J^\top \nabla_S` (`data_vjp`, checked against reverse mode through
    the render in `test_value_and_grad_match_direct_composition`)."""
    pb0, d0, beta = problem
    pb = switched(pb0, temper, model_sd, mode_grid)
    _, _, det = O.value_and_grad(pb, d0, beta)
    v, gS = _ping_factor_vg(pb.theta, temper, mode_grid, pb.dr)([jnp.asarray(S) for S in det["S"]],
                                                               [jnp.asarray(y) for y in pb.y],
                                                               [jnp.asarray(u) for u in pb.uses()])
    assert det["data"] == pytest.approx(float(v), rel=1e-10)
    g_ref = O.data_vjp(pb, d0, [np.asarray(g) for g in gS])
    np.testing.assert_allclose(det["grad_d_data"], g_ref, rtol=1e-6, atol=1e-8 * np.abs(g_ref).max())
    # the switches are in the value: the base case differs
    if (temper, model_sd, mode_grid) != (1.0, 0.0, 0):
        assert abs(O.value_and_grad(pb0, d0, beta)[2]["data"] - det["data"]) > 1.0


def test_warm_data_term_equals_the_cold_one_at_converged_modes(problem):
    """Started from the cold term's converged modes, the warm term's few Newton steps stay there: same value, modes
    and gradient (Gauss--Newton evaluates its trials warm)."""
    pb0, d0, beta = problem
    for pb in (pb0, switched(pb0, 0.5, 0.5, 5)):
        v0, (g0, _), det0 = O.value_and_grad(pb, d0, beta)
        v1, (g1, _), det1 = O.value_and_grad(pb, d0, beta, F=O.data_term(pb, warm=True), u0=det0["u"], S=det0["S"])
        assert v1 == pytest.approx(v0, rel=1e-12)
        for a, b in zip(det0["u"], det1["u"]):
            np.testing.assert_allclose(b, a, rtol=0, atol=1e-9)
        np.testing.assert_allclose(g1, g0, rtol=1e-8, atol=1e-10 * np.abs(g0).max())


@functools.cache
def _jtj(pb):
    r""":math:`J_r^\top J_r z` for the weighted predictions :math:`r = \sqrt{W_b} \log\bar I_b` of the ping bins, with the
    weights an argument, so one compile serves every case (the predicted means do not depend on the switches)."""
    rkey = O._key(pb)
    uses = pb.uses()
    psi, xi0 = O._psi(pb), jnp.zeros(pb.mesh.n_vertices)

    def r(x, W):
        Sx = [O._render_chunk(rkey, x["d"], jnp.asarray(pp), psi, xi0) for pp in pb.poses]
        out = []
        for p in range(2):
            for c in (0, 1):
                Ib, _ = P.predicted(Sx[p][:, c], x["u"][p][:, c][:, None], pb.theta, c, pb.dr)
                out.append((jnp.sqrt(W[p][:, c]) * jnp.where(uses[p][:, c], jnp.log(Ib), 0.0)).ravel())
        return jnp.concatenate(out) + 0.0 * x["beta"].sum()

    @jax.jit
    def JtJ(x, z, W):
        _, Jz = jax.jvp(lambda x: r(x, W), (x,), (z,))
        return jax.vjp(lambda x: r(x, W), x)[1](Jz)[0]

    return JtJ


@pytest.mark.parametrize("temper,model_sd,mode_grid", SWITCHES)
def test_ggn_matches_weighted_jacobian_products(problem, temper, model_sd, mode_grid):
    r""":math:`H z = J_r^\top J_r z` + priors, with :math:`J_r` from JAX through the full render.

    :math:`r` stacks the weighted predictions of the ping bins, :math:`\sqrt{W_b} \log\bar I_b`, at the
    assembly point; the weights are taken from `ggn` at that point (checked on their own in
    `test_ping_weights_are_temper_times_L_ping_times_the_responsibility`), so this checks every derivative and
    every block of the assembly in :math:`d`, :math:`\beta` and :math:`u`, under each case of the switches.
    """
    from bbf.inference import ggn
    from bbf.inference.loop import jacobians
    pb0, d0, beta = problem
    pb = switched(pb0, temper, model_sd, mode_grid)
    _, _, det = O.value_and_grad(pb, d0, beta)
    S, u_hat = det["S"], det["u"]
    J = jacobians(pb, d0)
    H = ggn.assemble(pb, J, S, u_hat)
    pw = ggn.ping_weights(pb, S, u_hat, pb.uses())
    W = [jnp.asarray(w[0]) for w in pw]
    x0 = {"d": jnp.asarray(d0), "beta": jnp.asarray(beta), "u": [jnp.asarray(u) for u in u_hat]}
    lay = ggn.layout(pb)
    n, ib, nb = lay["n"], lay["beta"], lay["n_beta"]
    assert set(lay) == {"n", "beta", "n_beta", "u", "u_pass", "size"}
    assert H.shape == (lay["size"],) * 2 and lay["size"] == n + nb + sum(2 * len(pp) for pp in pb.poses)
    JtJ = _jtj(pb0)
    rng = np.random.default_rng(5)
    for _ in range(2):
        z = jax.tree.map(lambda a: jnp.asarray(rng.standard_normal(np.shape(a))), x0)
        JtJz = JtJ(x0, z, W)
        flat = np.zeros(lay["size"])
        zf = np.zeros(lay["size"])
        for name, sl in (("d", slice(0, n)), ("beta", slice(ib, ib + nb))):
            flat[sl] = np.ravel(JtJz[name])
            zf[sl] = np.ravel(z[name])
        for p in range(2):
            o = lay["u_pass"][p]
            flat[o:o + u_hat[p].size] = np.ravel(JtJz["u"][p])
            zf[o:o + u_hat[p].size] = np.ravel(z["u"][p])
        # priors: (d, beta) and u
        db = np.concatenate([np.arange(n), ib + np.arange(nb)])
        flat[db] += pb.prior.joint_precision() @ zf[db]
        for p in range(2):
            o = lay["u_pass"][p]
            std = np.tile([pb.theta.at(0).log_kappa_std, pb.theta.at(1).log_kappa_std], len(pb.poses[p]))
            flat[o:o + 2 * len(pb.poses[p])] += zf[o:o + 2 * len(pb.poses[p])] / std**2
        Hz = H @ zf
        np.testing.assert_allclose(Hz, flat, rtol=1e-6, atol=1e-8 * np.abs(flat).max())
    # a Jacobian with the wrong number of columns is refused
    bad = [[[sp.csr_matrix(Jc[:, :-1]) for Jc in Jt] for Jt in Jp] for Jp in J]
    with pytest.raises(ValueError):
        ggn.assemble(pb, bad, S, u_hat)


def test_laplace_narrows_the_depths_under_the_swath(problem, problem_h):
    """The Laplace standard deviations: positive, at most the prior's, and well below it where the pings look."""
    from bbf.inference.laplace import laplace, marginal_variances
    from bbf.inference.loop import jacobians
    pb, d0, beta = problem
    pbh = problem_h[0]
    out = laplace(pbh, d0, beta, jacobians(pbh, d0), n_samples=100, rng=0)
    n = pb.mesh.n_vertices
    assert out["sd_d"].shape == (n,) and out["sd_beta"].shape == (pb.prior.n_beta,)
    assert np.all(out["sd_d"] > 0) and np.all(out["sd_beta"] > 0)
    assert out["H"].shape[0] == out["free"].size and out["free"].all()
    sd_prior = np.sqrt(marginal_variances(pb.prior.joint_precision(), 100, rng=0)[:n])
    assert np.all(out["sd_d"] < 1.1 * sd_prior)
    assert np.min(out["sd_d"] / sd_prior) < 0.3


def test_gauss_newton_refuses_a_non_finite_start(problem):
    from bbf.inference.gauss_newton import gauss_newton
    from bbf.inference.loop import jacobians
    pb, d0, beta = problem
    d = np.asarray(d0).copy()
    J = jacobians(pb, d)
    d[0] = np.nan
    with pytest.raises(FloatingPointError):
        gauss_newton(pb, d, beta, J, max_iter=1, log=lambda _: None)


def test_first_return_enters_value_gradient_and_ggn(problem):
    r"""With first echoes the objective gains exactly the first-return term, and :math:`H` gains :math:`A^\top W A` on the depths."""
    import dataclasses

    from bbf.inference import ggn
    from bbf.inference.loop import jacobians
    from bbf.ping.first_return import FirstReturn, first_return_term
    pb, d0, beta = problem
    rng = np.random.default_rng(3)
    r0 = [np.full((len(p), 2), DEPTH + SONAR_Z) + 0.2 * rng.standard_normal((len(p), 2)) for p in pb.poses]
    fr = FirstReturn(r0)
    pbr = dataclasses.replace(pb, first_return=fr)
    v0, (g0, gb0), det0 = O.value_and_grad(pb, d0, beta)
    v1, (g1, gb1), det1 = O.value_and_grad(pbr, d0, beta, F=O.data_term(pb))  # the same data term, compiled once
    val, grad, A, W = first_return_term(pb.mesh, d0, pb.poses, fr)
    assert det0["first_return"] is None
    assert v1 - v0 == pytest.approx(val, abs=1e-6 * abs(v0))
    assert O.value(pbr, d0, beta, F=O.data_term(pb)) == pytest.approx(v1, abs=1e-6 * abs(v1))
    np.testing.assert_allclose(g1 - g0, grad, atol=1e-8 * np.abs(g0).max())
    np.testing.assert_allclose(gb1, gb0)
    J = jacobians(pb, d0)
    H0 = ggn.assemble(pb, J, det0["S"], det0["u"])
    H1 = ggn.assemble(pbr, J, det1["S"], det1["u"], fr=det1["first_return"])
    n = pb.mesh.n_vertices
    diff = sp.csr_matrix(H1 - H0)
    expect = (A.T @ sp.diags(W) @ A).toarray()
    np.testing.assert_allclose(diff[:n, :n].toarray(), expect, atol=1e-9 * abs(H0).max())
    assert abs(diff[n:, :]).sum() < 1e-9 * abs(H0).max()  # nothing beyond the depth block


@pytest.mark.parametrize("temper,model_sd", [(1.0, 0.0), (0.5, 0.5)])
def test_ping_weights_are_temper_times_L_ping_times_the_responsibility(temper, model_sd):
    r"""The Fisher weight of a scored bin is :math:`\tau L_\mathrm{ping} r_b` with :math:`r_b` the main component's
    responsibility, written out with scipy; :math:`\partial \log \bar I` in S and u in closed form; unscored bins 0."""
    import dataclasses

    from scipy.stats import gamma as gamma_dist

    from bbf.inference import ggn
    th = P.Theta(noise=[1e-7, 2e-7], L=2.0, eps=[0.05, 0.1], eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0,
                 log_kappa_std=1.0, gain_db=[[0.0, 0.1, 2.0], [0.0, 0.05, 3.0]], model_sd=model_sd)
    rng = np.random.default_rng(21)
    n, B = 3, 64
    S = [rng.uniform(0, 3e-7, (n, 2, B))]
    u_hat = [rng.normal(0, 0.3, (n, 2))]
    y = [rng.gamma(1.0, 2e-7, (n, 2, B))]
    y[0][0, 0, :4] = 0.0  # non-positive bins carry no weight
    use = [rng.random((n, 2, B)) < 0.7]
    m = M.build(0.0, 4.0, 0.0, 4.0, h=1.0)
    prior = PR.Prior(m, 5.0, 2.0, mu_beta=np.array([DEPTH]), Sigma_beta=np.array([[1.0]]))
    pb = O.Problem(mesh=m, prior=prior, theta=th, poses=[np.zeros((n, 6))], y=y, labels=[np.ones((n, 2, B // 8), bool)],
                   u=np.zeros(1), dr=DR, temper=temper)
    W, a, c = ggn.ping_weights(pb, S, u_hat, use)[0]
    r = np.maximum(np.arange(B), 0.5) * DR
    L_ping = th.L / (1 + th.L * model_sd**2)
    for side in (0, 1):
        st = th.at(side)
        g = 10 ** ((st.gain_db[0] + st.gain_db[1] * r + st.gain_db[2] * np.log10(r)) / 10)
        ek = np.exp(u_hat[0][:, side])[:, None]
        Ib = g * (ek * S[0][:, side] + st.noise)
        Isp = Ib + g * (st.eta + st.zeta * np.exp(-r / st.ell))
        yy = y[0][:, side]
        with np.errstate(divide="ignore"):
            main = (1 - st.eps) * gamma_dist.pdf(yy, L_ping, scale=Ib / L_ping)
            resp = main / (main + st.eps * gamma_dist.pdf(yy, 1.0, scale=Isp))
        expect = np.where(use[0][:, side] & (yy > 0), temper * L_ping * resp, 0.0)
        np.testing.assert_allclose(W[:, side], expect, rtol=1e-9, atol=0)
        np.testing.assert_allclose(a[:, side], ek / (ek * S[0][:, side] + st.noise), rtol=1e-12)
        np.testing.assert_allclose(c[:, side], ek * S[0][:, side] / (ek * S[0][:, side] + st.noise), rtol=1e-12)
    assert np.all(W[0, 0, :4] == 0.0) and np.all(W[~use[0]] == 0.0) and (W > 0).any()
    # the weights follow theta's L_ping, not its L
    W0 = ggn.ping_weights(dataclasses.replace(pb, theta=dataclasses.replace(th, model_sd=0.0)), S, u_hat, use)[0][0]
    assert model_sd == 0.0 or not np.allclose(W0, W)


def test_render_follows_the_roughness(problem):
    """The problem's render with a rough theta is that theta's (`render_key` has the roughness): no compiled render of
    the smooth theta is reused for it."""
    import dataclasses
    pb, d0, _ = problem
    rough = dataclasses.replace(pb, theta=dataclasses.replace(pb.theta, roughness=0.2))
    S0, S1 = O.render(pb, d0), O.render(rough, d0)
    ref = np.asarray(jax.jit(lambda d: P.unit_intensities(pb.mesh, d, pb.poses[0], rough.theta, pb.u, pb.n_bins, pb.dr))(d0))
    np.testing.assert_allclose(S1[0], ref, rtol=1e-10, atol=1e-300)
    assert np.all(S1[0] >= S0[0]) and np.sum(S1[0]) > 1.01 * np.sum(S0[0])  # rough facets add backscatter
    np.testing.assert_array_equal(O.render(pb, d0)[0], S0[0])  # and the smooth one is still the smooth one


@pytest.mark.parametrize("low,high,factor", [(1.0, 4.0, 0.5), (0.5, 1.0, 1.0)])
def test_coarse_step_is_scaled_by_a_quantile_and_clipped(problem, monkeypatch, low, high, factor):
    r"""Gauss--Newton's coarse step: scaled so that the `COARSE_CAP_QUANTILE` quantile of :math:`|\Delta d|` on the vertices
    the data reach is at most `COARSE_MAX_STEP` (2 m), the trend with it, then every vertex clipped to 2 m.

    The step is planted (half the vertices `low`, half `high`, three at 20 times `high`), and every trial is made to
    ascend, so the accepted step is the processed one."""
    import importlib

    from bbf.inference import ggn
    GN = importlib.import_module("bbf.inference.gauss_newton")  # the module: the package exports its function by that name
    from bbf.inference.loop import jacobians
    pb, d0, beta = problem
    d0 = np.asarray(d0)
    n = pb.mesh.n_vertices
    lay = ggn.layout(pb)
    planted = np.zeros(lay["size"])
    planted[:n] = np.where(np.arange(n) % 2 == 0, low, high)
    big = np.array([5, n // 2, n - 7])
    planted[big] = 20 * high
    planted[lay["beta"] + 2] = 0.6
    planted[lay["u"]:] = 0.1
    monkeypatch.setattr(GN, "coarse_step", lambda H, g, P, lay: planted.copy())
    monkeypatch.setattr(GN, "value", lambda *a, **k: O.value(*a, **k) + 1e9)  # every trial ascends
    lines = []
    d1, b1, hist = GN.gauss_newton(pb, d0, beta, jacobians(pb, d0), max_iter=1, coarse=8.0, log=lines.append)
    assert GN.COARSE_MAX_STEP == 2.0 and GN.COARSE_CAP_QUANTILE == 0.95
    expect = np.clip(planted[:n] * factor, -2.0, 2.0)
    np.testing.assert_allclose(d1 - d0, expect, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b1 - beta, planted[lay["beta"]:lay["beta"] + 3] * factor, rtol=1e-12, atol=1e-15)
    assert "coarse 8 m" in lines[-1] and f"{len(big)} clipped" in lines[-1] and len(hist) == 2
