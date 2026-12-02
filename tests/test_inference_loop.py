import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import gamma as gamma_dist

from bbf import mesh as M
from bbf import ping as P
from bbf import prior as PR
from bbf.inference import init as I
from bbf.inference.loop import infer
from bbf.io import Pass

DEPTH, SONAR_Z = 20.0, -5.0
N_BINS, DR = 400, 0.1


def simulate_pass(m, d, poses, th, u, rng, name):
    S = np.asarray(P.unit_intensities(m, d, poses, th, u, N_BINS, DR))
    y = np.zeros_like(S)
    for t in range(len(poses)):
        for c in (0, 1):
            I_bar, I_sp = (np.asarray(a) for a in P.predicted(jnp.asarray(S[t, c]), rng.normal(0, 0.3), th, c, DR))
            spike = rng.random(N_BINS) < th.at(c).eps
            y[t, c] = np.where(spike, gamma_dist.rvs(1.0, scale=I_sp, random_state=rng),
                               gamma_dist.rvs(th.L, scale=I_bar / th.L, random_state=rng))
    return Pass(name=name, poses=poses, y=y, dr=DR, t=np.arange(len(poses)) * 0.1)


@pytest.fixture(scope="module")
def scene():
    r"""Two passes of 9 pings either side of a 3 m bump on a gentle tilt, and the start as `scripts/infer.py` makes it:
    the later first echo of each ping, a constant trend (the median depth under the tracks, sd 10 m) and the Matérn
    prior's conditional mean given those points, with the scripts' prior (:math:`\rho` 5 m, :math:`\sigma` 8 m, Student-t slope
    factor of scale 0.4 and 1 degree of freedom)."""
    m = M.build(-50.0, 50.0, -12.0, 12.0, h=1.0, origin=(0.0, 0.0), z_ref=0.0)
    v = m.vertices
    d_true = np.asarray(DEPTH - 3.0 * np.exp(-((v[:, 0] - 3) ** 2 + v[:, 1] ** 2) / (2 * 4.0**2)) + 0.03 * v[:, 0])
    th = P.Theta(noise=1e-7, L=0.6, eps=0.02, eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0, log_kappa_std=0.5)
    u = P.u_grid(N_BINS, DR, du=0.05)
    rng = np.random.default_rng(0)
    passes = []
    for i, x0 in enumerate((-6.0, 6.0)):
        poses = np.column_stack([np.full(9, x0), np.linspace(-4, 4, 9), np.full(9, SONAR_Z), np.zeros((9, 3))])
        ps = simulate_pass(m, jnp.asarray(d_true), poses, th, u, rng, f"x{x0}")
        passes.append(Pass(name=ps.name, poses=ps.poses, y=ps.y, dr=ps.dr, t=ps.t + 100.0 * i))  # passes 100 s apart
    r0 = [I.first_echo(p, th) for p in passes]
    pts = np.concatenate([I.first_echo_points(p, r) for p, r in zip(passes, r0)])
    beta0 = np.array([np.median(m.z_ref - pts[:, 2])])
    prior = PR.Prior(m, 5.0, 8.0, mu_beta=beta0, Sigma_beta=np.array([[100.0]]), slope=0.4, slope_nu=1.0)
    d0 = I.depths_from_points(m, pts, prior)
    seen = (np.abs(v[:, 1]) <= 4) & (np.abs(v[:, 0]) <= 30)  # both passes' swaths
    return {"m": m, "d_true": d_true, "th": th, "u": u, "passes": passes, "r0": r0, "beta0": beta0, "prior": prior,
            "d0": d0, "seen": seen, "near": seen & (np.abs(v[:, 0]) <= 15)}


@pytest.fixture(scope="module")
def run(scene):
    """The plain loop from the scripts' start: the ping factor and the prior, nothing else."""
    sc = scene
    return infer(sc["passes"], sc["m"], sc["prior"], sc["th"], sc["d0"], sc["beta0"], sc["u"], rounds=2, inner=8,
                 calib_every=3, chunk=9, log=lambda s: None)


@pytest.fixture(scope="module")
def full(scene):
    r"""The model as `scripts/infer.py` runs it (its `infer(...)` call, with its defaults), on the scene.

    As in the script: theta with the ping factor's model error 0.5 and roughness 0.1; first-return and horizon
    factors, far edges with nothing scored beyond them, labels left out 1 m past the first echo and nearer than 8 m;
    the shape fitted in the first round; log-kappa modes from 49 starts, temper rising 0.1, 0.3, 1 over the rounds,
    gains tied with sd 0.2; the ratio match on one-ring cells reassigned after every step (model error 0.5, visits of
    at least 3 bins); a coarse 8 m step every other iteration; the slope factor on the seen faces about a refitted
    8 m surface; 100 Laplace samples. The scale of the scene is the script's (1 m mesh, 8 m coarse grid), so the
    spacings are kept. Three rounds of 8 steps where the script runs 4: the schedule has reached 1 by the third
    (`test_a_temper_schedule_sets_each_rounds_temper` covers its repetition). `calib_every` 3 and `chunk` 9 for the
    scene's 9 pings a pass (the script's 50 and 32 would calibrate on one ping a pass).
    """
    import dataclasses

    from bbf.match import RatioMatch
    from bbf.ping.first_return import FirstReturn
    from bbf.ping.horizon import Horizon
    sc = scene
    th = dataclasses.replace(sc["th"], model_sd=0.5, roughness=0.1)
    lines = []
    rm = RatioMatch(model_sd=0.5, cells="ring", per_step=True, min_bins=3)
    out = infer(sc["passes"], sc["m"], sc["prior"], th, sc["d0"], sc["beta0"], sc["u"], rounds=3, inner=8,
                calib_every=3, chunk=9, first_return=FirstReturn(sc["r0"]), min_range=8.0, fit_shape=True,
                horizon=Horizon(), mode_grid=49, temper=[0.1, 0.3, 1.0], kappa_std=0.2, far_edge=True, far_extent=0.0,
                ratio=rm, coarse=[8.0], slope_seen=True, slope_coarse=8.0, onset_after=1.0, laplace_samples=100,
                log=lines.append)
    return out, lines, rm


def rmse(d, d_true, where):
    return float(np.sqrt(np.mean((d[where] - d_true[where]) ** 2)))


@pytest.mark.slow
def test_inference_ascends(run):
    for r in run["history"]:
        e = [h["ell"] for h in r["gn"]]
        # every accepted step ascends; a round may converge in one (the second does, against the measured floor)
        assert len(e) >= 2 and np.all(np.diff(e) > 0)


@pytest.mark.slow
def test_inference_recovers_the_bump_from_the_first_echo_start(scene, run, full):
    r"""From the scripts' start the full model recovers much of the bump, more than the plain loop, and its Laplace
    standard deviations are those of the seen seabed.

    Seeds 0, 1, 2 of the scene (start 1.09 m RMSE on the seen vertices, 0.86 m within 15 m of the bump): the full model
    reached 0.80, 0.75, 0.72 m seen (0.73, 0.69, 0.67 of the start) and 0.63, 0.38, 0.43 m near (0.73, 0.45, 0.50); the
    plain loop 0.95, 0.94, 0.96 m seen."""
    sc = scene
    out = full[0]
    d_true, seen, near = sc["d_true"], sc["seen"], sc["near"]
    start, fit, plain = (rmse(d, d_true, seen) for d in (sc["d0"], out["d"], run["d"]))
    assert fit < 0.85 * start
    assert rmse(out["d"], d_true, near) < 0.8 * rmse(sc["d0"], d_true, near)
    assert fit < plain < start


@pytest.mark.slow
def test_inference_fits_the_shape_once():
    """With `fit_shape`, the shape is fitted once, in the first round, and the labels follow it."""
    import dataclasses

    from bbf.inference.loop import labels_of
    m = M.build(-50.0, 50.0, -12.0, 12.0, h=1.0, origin=(0.0, 0.0), z_ref=0.0)
    v = m.vertices
    d_true = np.asarray(DEPTH - 0.15 * np.cos(v[:, 0]))
    th = P.Theta(noise=1e-7, L=5.0, eps=0.02, eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0, log_kappa_std=0.5)
    u = P.u_grid(N_BINS, DR, du=0.05)
    rng = np.random.default_rng(2)
    passes = []
    for x0 in (-8.0, 8.0):
        poses = np.column_stack([np.full(9, x0), np.linspace(-4, 4, 9), np.full(9, SONAR_Z), np.zeros((9, 3))])
        S = np.asarray(P.unit_intensities(m, jnp.asarray(d_true), poses, th, u, N_BINS, DR))
        y = rng.gamma(th.L, (S + 1e-7) / th.L)
        passes.append(Pass(name=f"x{x0}", poses=poses, y=y, dr=DR, t=np.arange(9) * 0.1))
    beta = np.array([0.0, 0.0, DEPTH])
    prior = PR.Prior(m, 4.0, 0.5, mu_beta=beta, Sigma_beta=np.diag([0.01, 0.01, 1.0]))
    assumed = dataclasses.replace(th, L=15.0, eps=0.2)  # what a level would assume for independent bins
    lines = []
    out = infer(passes, m, prior, assumed, np.full(m.n_vertices, DEPTH), beta, u, rounds=2, inner=4, calib_every=1,
                chunk=9, fit_shape=True, log=lines.append)
    fitted = out["theta"]
    assert 3.0 < fitted.L < 6.0  # the true shape is 5, from the assumed 15
    assert np.all(np.asarray(fitted.eps) < 0.1)
    shape_lines = [line for line in lines if "shape L" in line]
    assert len(shape_lines) == 1 and shape_lines[0].startswith("round 0:")  # once, in the first round
    for ps, lab in zip(passes, out["problem"].labels):
        np.testing.assert_array_equal(lab, labels_of(ps, fitted))
    assert not np.array_equal(out["problem"].labels[0], labels_of(passes[0], assumed))
    for r in out["history"]:
        assert np.all(np.diff([h["ell"] for h in r["gn"]]) > 0)


@pytest.mark.slow
def test_inference_passes_the_objective_switches_on(full):
    """`mode_grid` and the temper schedule reach the problem, round by round, and the loop ascends under them."""
    out, lines, _ = full
    pb = out["problem"]
    assert (pb.mode_grid, pb.temper) == (49, 1.0)
    assert [s for s in lines if "(continuation)" in s] == [
        "round 0: temper 0.1 (continuation)", "round 1: temper 0.3 (continuation)", "round 2: temper 1.0 (continuation)"]
    steps = [h for r in out["history"] for h in r["gn"] if "rho" in h]
    assert len(steps) > 3 and all(h["gain"] > 0 for h in steps)


@pytest.mark.slow
def test_inference_with_the_geometric_factors_and_the_ratio_match(scene, full):
    """The loop as `scripts/infer.py` runs it (`full`): every accepted step ascends within its assignment, coarse steps
    are taken, the gains are tied, the ratio match is reassigned after every step and ends on the assignment of the
    final depths, the shape is fitted once, the labels are scored, and the Laplace step and the maps come out."""
    from bbf.inference.objective import render_footprints
    from bbf.match.ratio import assign
    sc = scene
    m = sc["m"]
    out, lines, rm = full
    steps = [h for r in out["history"] for h in r["gn"] if "rho" in h]
    assert len(steps) >= 12 and all(h["gain"] > 0 for h in steps)  # the gain of each step, before its reassignment
    assert sum(", coarse 8 m," in s for s in lines) >= 1
    pb = out["problem"]
    np.testing.assert_array_equal(np.asarray(pb.theta.log_kappa_std), [0.2, 0.2])
    assert pb.theta.model_sd == 0.5 and pb.theta.roughness == 0.1
    shape_lines = [s for s in lines if "shape L" in s]
    assert len(shape_lines) == 1 and shape_lines[0].startswith("round 0:")
    # the ratio match: reassigned after every accepted step, and the problem ends with the assignment of the final depths
    assert sum("reassigned (" in s for s in lines) == len(steps)
    assert pb.ratio is not None and pb.ratio.n_cells > 20 and pb.ratio.shape is not None and pb.ratio_gain is not None
    _, fp = render_footprints(pb, out["d"])
    ref = assign(fp, [p.t for p in sc["passes"]], pb.y, pb.uses_all(), float(pb.theta.L), rm, m)
    for a, b in zip(pb.ratio.unit, ref.unit, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(pb.ratio.unit_cell, ref.unit_cell)
    np.testing.assert_allclose(pb.ratio.Y, ref.Y, rtol=1e-12)
    np.testing.assert_array_equal(pb.ratio.cell_key, ref.cell_key)
    # the factors and the labels they score
    assert pb.first_return is not None and pb.horizon is not None
    assert sum(int(h.sum()) for h in pb.horizon.use) > 0
    assert sum("horizon factor scores" in s for s in lines) >= 3
    # what the script writes
    for k in ("precision", "precision_free", "scored_faces", "cell_key", "log_kappa_cell", "sd_d", "sd_beta"):
        assert k in out
    assert out["precision"].shape == (out["precision_free"].size,) * 2 and out["precision_free"][: m.n_vertices].all()
    assert out["scored_faces"].shape == (len(m.triangles),) and 0 < out["scored_faces"].mean() < 1
    np.testing.assert_array_equal(out["cell_key"], pb.ratio.cell_key)
    assert out["log_kappa_cell"].shape == (pb.ratio.n_cells,) and np.all(np.isfinite(out["log_kappa_cell"]))
    assert out["sd_d"].shape == (m.n_vertices,) and np.all(np.isfinite(out["sd_d"])) and np.all(out["sd_d"] > 0)
    tri_seen = np.zeros(m.n_vertices, bool)
    tri_seen[m.triangles[out["scored_faces"]].ravel()] = True
    assert np.median(out["sd_d"][tri_seen]) < 0.2 * np.median(out["sd_d"][~tri_seen])
    assert out["sd_beta"].shape == sc["beta0"].shape
    # and the depths improve on the start where the data are (the thresholds: `test_inference_recovers_the_bump...`)
    assert rmse(out["d"], sc["d_true"], sc["seen"]) < rmse(sc["d0"], sc["d_true"], sc["seen"])

def test_a_round_labels_beyond_the_far_edge_dark_and_measures_slopes_from_the_coarse_surface():
    """One round's set-up as the scripts configure it, on a pass whose starboard seabed ends at 22 m (the intensity
    falls by e^5 and stays there, still above the water column's floor): every block beyond the far edge is labelled
    dark and, with `far_extent` 0, none of them is scored by the horizon factor; the blocks within `onset_after` past the
    first echo are left out; and the slope factor measures from the least-squares surface on the 8 m grid, which a start
    in that grid's span reproduces, so the slope factor is at its minimum there."""
    import dataclasses

    from bbf.inference.gauss_newton import coarse_basis
    from bbf.inference.loop import beyond, labels_of
    from bbf.ping.horizon import Horizon
    from bbf.ping.shadow import onset_valid
    n_bins = 300
    m = M.build(-35.0, 35.0, -6.0, 6.0, h=1.0, origin=(0.0, 0.0), z_ref=0.0)
    th = P.Theta(noise=1e-8, L=0.6, eps=0.02, eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0, log_kappa_std=0.5)
    u = P.u_grid(n_bins, DR, du=0.05)
    rng = np.random.default_rng(0)
    poses = np.column_stack([np.zeros(4), np.linspace(-1.5, 1.5, 4), np.full(4, SONAR_Z), np.zeros((4, 3))])
    mean = np.asarray(P.unit_intensities(m, jnp.full(m.n_vertices, DEPTH), poses, th, u, n_bins, DR)) + th.at(0).noise
    r = np.arange(n_bins) * DR
    mean[:, 1, r > 22.0] *= np.exp(-5.0)  # starboard: the seabed ends at 22 m
    ps = Pass(name="edge", poses=poses, y=rng.gamma(th.L, mean / th.L), dr=DR, t=np.arange(4) * 0.1)
    beta = np.array([DEPTH])
    prior = PR.Prior(m, 5.0, 8.0, mu_beta=beta, Sigma_beta=np.array([[100.0]]), slope=0.4, slope_nu=1.0)
    Pc = coarse_basis(m, 8.0)
    d0 = DEPTH + Pc @ rng.normal(0.0, 0.3, Pc.shape[1])  # a start the 8 m grid spans
    lines = []
    out = infer([ps], m, prior, th, d0, beta, u, rounds=1, inner=0, calib_every=1, chunk=4, horizon=Horizon(),
                far_edge=True, far_extent=0.0, onset_after=1.0, min_range=3.0, slope_coarse=8.0, log=lines.append)
    pb = out["problem"]
    # the far edges, as the round finds them, and the labels beyond them dark
    floor = dataclasses.replace(th, floor=out["theta"].floor)
    r0 = I.first_echo(ps, th)
    far = I.far_edge(ps, floor, r0)
    assert np.isnan(far[:, 0]).all() and np.all(np.abs(far[:, 1] - 22.0) < 1.5)
    lab = labels_of(ps, floor)
    block_dr = th.block * DR
    rb = (np.arange(lab.shape[-1]) + 0.5) * block_dr
    past = rb >= np.nan_to_num(far, nan=np.inf)[..., None]
    assert lab[past].sum() > 10  # against the floor, lit seabed beyond the edge
    np.testing.assert_array_equal(pb.labels[0], lab & ~past)
    assert f"{int(lab[past].sum())} lit blocks beyond it labelled dark" in " ".join(lines)
    assert pb.horizon is not None and not pb.horizon.use[0][past].any() and pb.horizon.use[0].any()
    # the blocks within 1 m past the first echo (and the onset before it) are not scored; nor those nearer than 3 m
    nb = lab.shape[-1]
    np.testing.assert_array_equal(pb.valid[0], onset_valid(r0, nb, block_dr, 1.5, after=1.0) & beyond(nb, block_dr, 3.0))
    assert (onset_valid(r0, nb, block_dr, 1.5) & ~pb.valid[0] & beyond(nb, block_dr, 3.0)).any()
    # the slope factor's surface: the start itself, so its gradient is the Matern part's alone
    sm = pb.prior.slope_mean
    assert sm is not None
    np.testing.assert_allclose(sm, d0 - DEPTH, atol=1e-4)
    matern = PR.Prior(m, 5.0, 8.0, mu_beta=beta, Sigma_beta=np.array([[100.0]]))
    g, g_m = pb.prior.grad(d0, beta)[0], matern.grad(d0, beta)[0]
    np.testing.assert_allclose(g, g_m, atol=1e-3 * np.abs(g_m).max())
    assert np.abs(prior.grad(d0, beta)[0] - g_m).max() > 0.1 * np.abs(g_m).max()  # about a level surface it is not
