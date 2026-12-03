"""The navigation term: the graph's rows in the poses and its mixed block C against finite differences of Ola's code."""
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest
from gtsam_scene import (
    DEPTH,
    DR,
    SLOPEC_RATIO,
    TwoPassScene,
    ping_times,
    quiet,
    slopec_problem,
)

from bbf import prior as PR
from bbf.inference import objective as O
from bbf.inference.loop import jacobians, with_ratio
from bbf.ping import first_return
from bbf.ping import horizon as Hz
from bbf_gtsam.first_return import first_return_rows
from bbf_gtsam.horizon import horizon_rows
from bbf_gtsam.keys import POSE_DIM, B, D
from bbf_gtsam.navigation import mixed_block, mode_sensitivity, navigation_covariance
from bbf_gtsam.pose_rows import (
    first_return_pose_rows,
    horizon_pose_rows,
    n_pose_columns,
    pose_column,
)

POSITION_STEP, ANGLE_STEP = 1e-4, 1e-5  # central-difference steps: m for x, y, z; rad for roll, pitch, yaw
# the horizon's margins have kinks where a sample changes triangle or crest; at 1e-4 m a difference straddled one
# (0.4 % off, and 0 to 6 digits from 3e-5 m down), so its differences take smaller steps
HORIZON_POSITION_STEP, HORIZON_ANGLE_STEP = 1e-5, 1e-6


def problem(scene: TwoPassScene) -> O.Problem:
    """The two-pass scene with a constant mean and the first-return factor."""
    sc = scene
    prior = PR.Prior(sc.mesh, 5.0, 2.0, mu_beta=np.array([DEPTH]), Sigma_beta=np.array([[25.0]]))
    pb = O.Problem(mesh=sc.mesh, prior=prior, theta=sc.theta, poses=sc.poses, y=sc.y, labels=sc.labels, u=sc.u, dr=DR,
                   chunk=4)
    return dataclasses.replace(pb, first_return=first_return.FirstReturn(sc.r0))


def moved(pb: O.Problem, p: int, t: int, k: int, h: float) -> O.Problem:
    """pb with component k of ping (p, t)'s pose moved by h."""
    poses = [x.copy() for x in pb.poses]
    poses[p][t, k] += h
    return dataclasses.replace(pb, poses=poses)


def step(k: int) -> float:
    return POSITION_STEP if k < 3 else ANGLE_STEP


def test_pose_jacobians_are_finite_differences(two_pass: TwoPassScene) -> None:
    """dS/dx of every component of one ping against central differences of Ola's render."""
    pb = problem(two_pass)
    d = two_pass.d_true
    p, t = 1, 2
    dS_dx = O.pose_jacobians(pb, d)[p][t]  # (2, B, 6)
    for k in range(POSE_DIM):
        h = step(k)
        fd = (O.render(moved(pb, p, t, k, h), d)[p][t] - O.render(moved(pb, p, t, k, -h), d)[p][t]) / (2 * h)
        np.testing.assert_allclose(dS_dx[..., k], fd, rtol=1e-4, atol=1e-6 * np.abs(fd).max())


def test_first_return_pose_rows_are_finite_differences(two_pass: TwoPassScene) -> None:
    """The whitened first-return rows in the pose: sqrt(W) times central differences of Ola's soft-min range."""
    pb = problem(two_pass)
    d = two_pass.d_true
    p, t = 0, 1
    rows = first_return_rows(pb, p, t, d)
    got = first_return_pose_rows(pb, p, t, d, rows)
    fr = pb.first_return
    assert fr is not None
    u = jnp.asarray(fr.u)
    fd = np.zeros((2, POSE_DIM))
    for c in (0, 1):
        for k in range(POSE_DIM):
            h = step(k)
            r = [float(first_return.nearest(pb.mesh, jnp.asarray(d), jnp.asarray(moved(pb, p, t, k, s * h).poses[p][t]),
                                            c, u, fr.tau)[0]) for s in (1, -1)]
            fd[c, k] = (r[0] - r[1]) / (2 * h)
    assert got.shape == (2, POSE_DIM)  # both sides reach the mesh in this scene
    np.testing.assert_allclose(got, np.sqrt(rows.W)[:, None] * fd, rtol=1e-4, atol=1e-8)


def scored_margins(pb: O.Problem, p: int, t: int, d: np.ndarray) -> np.ndarray:
    """Ola's margins of ping (p, t)'s scored blocks (`Horizon.use` with enough predicted seabed), port's first."""
    hz = pb.horizon
    assert hz is not None and hz.use is not None
    nb = pb.labels[p].shape[-1]
    out = []
    for c in (0, 1):
        m, den = Hz.margins(pb.mesh, d, pb.poses[p][t:t + 1], c, pb.theta, pb.u, pb.dr, nb, hz)
        out.append(m[0][hz.use[p][t, c] & (den[0] >= hz.den_min)])
    return np.concatenate(out)


def horizon_fd(pb: O.Problem, p: int, t: int, d: np.ndarray) -> np.ndarray:
    """(scored blocks, POSE_DIM): central differences of ping (p, t)'s scored margins in its pose."""
    cols = []
    for k in range(POSE_DIM):
        h = HORIZON_POSITION_STEP if k < 3 else HORIZON_ANGLE_STEP
        cols.append((scored_margins(moved(pb, p, t, k, h), p, t, d) - scored_margins(moved(pb, p, t, k, -h), p, t, d)) / (2 * h))
    return np.stack(cols, axis=1)


HORIZON_PINGS = ((0, 1), (1, 2))  # pings of the scene with scored horizon blocks on both sides


def test_horizon_pose_rows_are_finite_differences(two_pass: TwoPassScene) -> None:
    """The whitened horizon rows in the pose: sqrt(W) times central differences of Ola's block margins."""
    pb = slopec_problem(two_pass, ratio=False)
    d = two_pass.d0
    for p, t in HORIZON_PINGS:
        rows = horizon_rows(pb, p, t, d)
        got = horizon_pose_rows(pb, p, t, d, rows)
        assert len(got) > 5
        fd = np.sqrt(rows.W)[rows.W > 0, None] * horizon_fd(pb, p, t, d)[rows.W > 0]
        np.testing.assert_allclose(got, fd, rtol=1e-4, atol=1e-6 * np.abs(fd).max())


def test_mixed_block_takes_the_horizon_rows(two_pass: TwoPassScene) -> None:
    """The horizon factor's part of C (C with it less C without it) in one ping's pose columns is -A^T W dm/dx, with A and W
    from Ola's `horizon_term` on that ping and dm/dx central differences of his margins."""
    pb = slopec_problem(two_pass, ratio=False)
    d, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d)
    C, _, cols = mixed_block(pb, J, d, beta)
    C0, _, cols0 = mixed_block(dataclasses.replace(pb, horizon=None), J, d, beta)
    n = pb.mesh.n_vertices
    rows, rows0 = (np.array([c[D(i)].start for i in range(n)]) for c in (cols, cols0))
    hz = pb.horizon
    assert hz is not None and hz.use is not None
    for p, t in HORIZON_PINGS:
        first = pose_column(pb, p, t)
        got = (C[rows][:, first:first + POSE_DIM] - C0[rows0][:, first:first + POSE_DIM]).toarray()
        one = dataclasses.replace(hz, use=[hz.use[p][t:t + 1]])
        _, _, A, W = Hz.horizon_term(pb.mesh, d, [pb.poses[p][t:t + 1]], [pb.labels[p][t:t + 1]], pb.theta, pb.u, pb.dr, one)
        want = -(A.T @ (W[:, None] * horizon_fd(pb, p, t, d)))
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6 * np.abs(want).max())
        assert np.abs(want).max() > 0


def noise_free(pb: O.Problem, d: np.ndarray) -> O.Problem:
    """pb with intensities equal to their render at d, every block lit and scored, and no first-return factor: the
    GGN's dropped terms vanish there."""
    y = [np.maximum(s, 1e-12) for s in O.render(pb, d)]
    return dataclasses.replace(pb, y=y, labels=[np.ones_like(lab) for lab in pb.labels], first_return=None)


def test_mixed_block_takes_the_first_return_rows(two_pass: TwoPassScene) -> None:
    """The first-return factor's part of C (C with it less C without it) in one ping's pose columns is -A^T W dr/dx, with
    A and W from Ola's `first_return_term` on that ping and dr/dx central differences of his soft-min range."""
    pb = problem(two_pass)
    fr = pb.first_return
    assert fr is not None
    d, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d)
    C, _, cols = mixed_block(pb, J, d, beta)
    C0, _, cols0 = mixed_block(dataclasses.replace(pb, first_return=None), J, d, beta)
    n = pb.mesh.n_vertices
    rows, rows0 = (np.array([c[D(i)].start for i in range(n)]) for c in (cols, cols0))
    u = jnp.asarray(fr.u)
    for p, t in ((0, 1), (1, 3)):
        first = pose_column(pb, p, t)
        got = (C[rows][:, first:first + POSE_DIM] - C0[rows0][:, first:first + POSE_DIM]).toarray()
        one = dataclasses.replace(fr, r0=[np.asarray(fr.r0[p])[t:t + 1]], r_max_fixed=fr.r_max)
        _, _, A, W = first_return.first_return_term(pb.mesh, d, [pb.poses[p][t:t + 1]], one)
        fd = np.zeros((2, POSE_DIM))
        for c in (0, 1):
            for k in range(POSE_DIM):
                h = step(k)
                r = [float(first_return.nearest(pb.mesh, jnp.asarray(d), jnp.asarray(moved(pb, p, t, k, s * h).poses[p][t]),
                                                c, u, fr.tau)[0]) for s in (1, -1)]
                fd[c, k] = (r[0] - r[1]) / (2 * h)
        assert A.get_shape()[0] == 2  # both sides reach the mesh in this scene
        want = -(A.T @ (W[:, None] * fd))
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6 * np.abs(want).max())
        assert np.abs(want).max() > 0


@pytest.mark.slow
@pytest.mark.parametrize("ratio", [False, True])
def test_mixed_block_is_the_derivative_of_the_gradient(two_pass: TwoPassScene, ratio: bool) -> None:
    """On noise-free data at the true seabed, -C (the GGN mixed block) is the pose derivative of Ola's exact gradient in d;
    with `ratio`, the ring cells matched there (gains and shapes held), so the cells' part of C is in it.

    Agreement is to the GGN's own accuracy (its remaining dropped terms: spikes, the log-gain prior), so the check is on
    direction (cosine) and size; measured 2026-11-29: cosine 0.98 to 0.9997, size within 7 to 23 percent. With the cells
    the dropped terms weigh more (the cells' score is not 0 on noise-free data, and their C is 15x smaller than the ping
    factor's alone): per column cosine 0.948 to 0.999, so the check is over the six columns together, which tells the
    cells' part apart from none (mean cosine 0.942, median error 0.30) or a flipped one (0.826, 0.57); measured
    2026-12-02: 0.981, 0.21.
    """
    pb = noise_free(problem(two_pass), two_pass.d_true)
    if ratio:
        pb = with_ratio(pb, two_pass.d_true, ping_times(two_pass), SLOPEC_RATIO, log=quiet)
        assert pb.ratio is not None and pb.ratio.n_units > 20
    d, beta = two_pass.d_true, np.array([DEPTH])
    J = jacobians(pb, d)
    C, _, cols = mixed_block(pb, J, d, beta)
    rows = np.array([cols[D(i)].start for i in range(pb.mesh.n_vertices)])
    cosine, error = [], []
    for p, t in ((0, 2), (1, 1)):
        for k in (0, 1, 2):  # x, y, z
            h = step(k)
            g = [O.value_and_grad(moved(pb, p, t, k, s * h), d, beta)[1][0] for s in (1, -1)]
            fd = (g[0] - g[1]) / (2 * h)
            c = C[rows, pose_column(pb, p, t) + k].toarray().ravel()
            cosine.append(c @ fd / (np.linalg.norm(c) * np.linalg.norm(fd)))
            error.append(np.linalg.norm(c - fd) / np.linalg.norm(fd))
    if ratio:
        assert np.mean(cosine) > 0.97 and np.median(error) < 0.25, (cosine, error)
    else:
        assert min(cosine) > 0.97 and max(error) < 0.3, (cosine, error)


def test_navigation_covariance_scales_with_the_trajectory_error(two_pass: TwoPassScene) -> None:
    """On the slopec problem (horizon, first return, ring cells): no trajectory error gives no navigation term; the term is
    diag(M Sigma_x M^T) with M = H^-1 C from `mode_sensitivity` (a dense solve per pose column, where the covariance
    solves per direction of Sigma_x); doubling the standard deviation doubles it; a wrong shape raises."""
    pb = slopec_problem(two_pass)
    d, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d)
    n_pose = n_pose_columns(pb)
    assert np.all(navigation_covariance(pb, J, d, beta, np.zeros((n_pose, n_pose)))["sd_d"] == 0)
    sigma = np.diag(np.tile([0.1, 0.1, 0.0, 0.0, 0.0, 0.01], n_pose // POSE_DIM)) ** 2  # x, y, yaw drift; z, roll, pitch held
    one = navigation_covariance(pb, J, d, beta, sigma)
    two = navigation_covariance(pb, J, d, beta, 4 * sigma)
    assert one["sd_d"].max() > 0
    M, cols = mode_sensitivity(pb, J, d, beta)
    var = np.einsum("ij,jk,ik->i", M, sigma, M)
    rows = np.array([cols[D(i)].start for i in range(pb.mesh.n_vertices)])
    np.testing.assert_allclose(one["sd_d"], np.sqrt(var[rows]), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(one["sd_beta"], np.sqrt(var[cols[B(0)]]), rtol=1e-8)
    np.testing.assert_allclose(two["sd_d"], 2 * one["sd_d"], rtol=1e-10)
    with pytest.raises(ValueError, match="sigma_x"):
        navigation_covariance(pb, J, d, beta, np.eye(3))
