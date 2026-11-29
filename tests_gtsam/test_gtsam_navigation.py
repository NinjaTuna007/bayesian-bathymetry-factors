"""The navigation term: the graph's rows in the poses and its mixed block C against finite differences of Ola's code."""
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from bbf import prior as PR
from bbf.inference import objective as O
from bbf.inference.loop import jacobians
from bbf.ping import first_return
from bbf_gtsam.first_return import first_return_rows
from bbf_gtsam.keys import D, POSE_DIM
from bbf_gtsam.navigation import mixed_block, navigation_covariance
from bbf_gtsam.pose_rows import first_return_pose_rows, n_pose_columns, pose_column
from gtsam_scene import DEPTH, DR, TwoPassScene

POSITION_STEP, ANGLE_STEP = 1e-4, 1e-5  # central-difference steps: m for x, y, z; rad for roll, pitch, yaw


def problem(scene: TwoPassScene) -> O.Problem:
    """The two-pass scene with a constant mean and the first-return factor; no horizon (`navigation` does not take it)."""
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
    u = jnp.asarray(pb.first_return.u)
    fd = np.zeros((2, POSE_DIM))
    for c in (0, 1):
        for k in range(POSE_DIM):
            h = step(k)
            r = [float(first_return.nearest(pb.mesh, jnp.asarray(d), jnp.asarray(moved(pb, p, t, k, s * h).poses[p][t]),
                                            c, u, pb.first_return.tau)[0]) for s in (1, -1)]
            fd[c, k] = (r[0] - r[1]) / (2 * h)
    assert got.shape == (2, POSE_DIM)  # both sides reach the mesh in this scene
    np.testing.assert_allclose(got, np.sqrt(rows.W)[:, None] * fd, rtol=1e-4, atol=1e-8)


def noise_free(pb: O.Problem, d: np.ndarray) -> O.Problem:
    """pb with intensities equal to their render at d and every block lit: the GGN's dropped terms vanish there.

    Every block lit drops the dark-block shadow term, whose pseudo-residual is 1 on a dark block even on clean data.
    """
    y = [np.maximum(s, 1e-12) for s in O.render(pb, d)]
    return dataclasses.replace(pb, y=y, labels=[np.ones_like(lab) for lab in pb.labels], first_return=None)


@pytest.mark.slow
def test_mixed_block_is_the_derivative_of_the_gradient(two_pass: TwoPassScene) -> None:
    """On noise-free data at the true seabed, -C (the GGN mixed block) is the pose derivative of Ola's exact gradient in d.

    Agreement is to the GGN's own accuracy (its remaining dropped terms: spikes, the log-gain prior), so the check is on
    direction (cosine) and size; measured 2026-11-29: cosine 0.98 to 0.9997, size within 7 to 23 percent.
    """
    pb = noise_free(problem(two_pass), two_pass.d_true)
    d, beta = two_pass.d_true, np.array([DEPTH])
    J = jacobians(pb, d, None)
    C, _, cols = mixed_block(pb, J, d, beta)
    rows = np.array([cols[D(i)].start for i in range(pb.mesh.n_vertices)])
    for p, t in ((0, 2), (1, 1)):
        for k in (0, 1, 2):  # x, y, z
            h = step(k)
            g = [O.value_and_grad(moved(pb, p, t, k, s * h), d, beta)[1][0] for s in (1, -1)]
            fd = (g[0] - g[1]) / (2 * h)
            c = C[rows, pose_column(pb, p, t) + k].toarray().ravel()
            assert c @ fd / (np.linalg.norm(c) * np.linalg.norm(fd)) > 0.97
            assert np.linalg.norm(c - fd) < 0.3 * np.linalg.norm(fd)


def test_navigation_covariance_scales_with_the_trajectory_error(two_pass: TwoPassScene) -> None:
    """No trajectory error gives no navigation term; doubling the standard deviation doubles it; a wrong shape raises."""
    pb = problem(two_pass)
    d, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d, None)
    n_pose = n_pose_columns(pb)
    assert np.all(navigation_covariance(pb, J, d, beta, np.zeros((n_pose, n_pose)))["sd_d"] == 0)
    sigma = np.diag(np.tile([0.1, 0.1, 0.0, 0.0, 0.0, 0.01], n_pose // POSE_DIM)) ** 2  # x, y, yaw drift; z, roll, pitch held
    one = navigation_covariance(pb, J, d, beta, sigma)
    two = navigation_covariance(pb, J, d, beta, 4 * sigma)
    assert one["sd_d"].max() > 0
    np.testing.assert_allclose(two["sd_d"], 2 * one["sd_d"], rtol=1e-10)
    with pytest.raises(ValueError, match="sigma_x"):
        navigation_covariance(pb, J, d, beta, np.eye(3))
