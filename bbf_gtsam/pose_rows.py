r"""The graph's rows in the poses: how each factor's prediction moves when a ping's pose moves.

The paper's navigation term (eq. consider_covariance) needs the mixed derivative of the log posterior in
the map and the trajectory. Under the generalized Gauss--Newton approximation that is
:math:`-A_\theta^\top A_\text{pose}`, with :math:`A_\theta` the factors' whitened rows in the map's variables and
:math:`A_\text{pose}` the same rows in the poses: the same weights on the prediction's derivative in the pose
in place of its derivative in the depths. The render's derivative in the pose, dS_dx, is Ola's render in
forward mode (`bbf.inference.objective.pose_jacobians`).

A pose is Ola's 6-vector (x, y, z in m; roll, pitch, yaw in rad), mesh-local, z up, yaw the NED heading
(`bbf.ping.geometry.pose_frame`). Pose columns are numbered pass-major, ping-major, `POSE_DIM` per ping
(`pose_column`, `n_pose_columns`).
"""
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from bbf.inference.objective import Problem
from bbf.ping.first_return import nearest
from bbf.ping.horizon import margin_function
from bbf_gtsam.depth_rows import DepthRows
from bbf_gtsam.keys import POSE_DIM
from bbf_gtsam.ratio_match import MatchAt, cell_rows


def pose_column(problem: Problem, p: int, t: int) -> int:
    """First pose column of ping t of pass p: passes concatenated, `POSE_DIM` columns per ping."""
    return POSE_DIM * (sum(len(x) for x in problem.poses[:p]) + t)


def n_pose_columns(problem: Problem) -> int:
    """Pose columns of the whole problem: `POSE_DIM` per ping of every pass."""
    return POSE_DIM * sum(len(x) for x in problem.poses)


def first_return_pose_rows(problem: Problem,
                           p: int,
                           t: int,
                           d: np.ndarray,
                           rows: DepthRows) -> np.ndarray:
    r"""Whitened first-return rows of ping (p, t) in its pose (m, `POSE_DIM`), in the order of `first_return.first_return_rows`.

    rows: that ping's `DepthRows` at d. A side has a row when its echo was observed and its curve reaches the
    mesh, port first (`bbf.ping.first_return.first_return_term`); only the rows with weight are kept, as
    `depth_rows.whitened_rows` keeps them.
    """
    term = problem.first_return
    if term is None:
        raise ValueError("the problem has no first-return factor")
    pose = jnp.asarray(problem.poses[p][t])
    u = jnp.asarray(term.u)
    d_ = jnp.asarray(d, dtype=float)
    out = []
    for side in (0, 1):
        on_mesh = bool(nearest(problem.mesh, d_, pose, side, u, term.tau)[1])
        if on_mesh and np.isfinite(np.asarray(term.r0[p], dtype=float)[t, side]):
            out.append(np.asarray(jax.jacfwd(lambda x, c=side: nearest(problem.mesh, d_, x, c, u, term.tau)[0])(pose)))
    if len(out) != len(rows.W):
        raise RuntimeError(f"ping ({p}, {t}): {len(out)} first-return sides on the mesh, {len(rows.W)} rows")
    scored = rows.W > 0
    if not scored.any():
        return np.zeros((0, POSE_DIM))
    return np.sqrt(rows.W[scored])[:, None] * np.stack(out)[scored]


def horizon_pose_rows(problem: Problem,
                      p: int,
                      t: int,
                      d: np.ndarray,
                      rows: DepthRows) -> np.ndarray:
    r"""Whitened horizon rows of ping (p, t) in its pose (m, `POSE_DIM`), in the order of `horizon.horizon_rows`.

    rows: that ping's `DepthRows` at d. Row j is :math:`\sqrt{W_j}\, \partial m_j / \partial x`, the block's margin
    (`bbf.ping.horizon`) differentiated in forward mode through Ola's own compiled margins, with the discrete choices
    (each sample's triangle and crest) held, as his depth rows hold them. The scored blocks are his: `Horizon.use`
    and enough predicted seabed (`den_min`), port's blocks first; only the rows with weight are kept, as
    `depth_rows.whitened_rows` keeps them.
    """
    hz, th = problem.horizon, problem.theta
    if hz is None or hz.use is None:
        raise ValueError("the problem has no horizon factor, or its scored blocks are not set")
    nb = problem.labels[p].shape[-1]
    pose = jnp.asarray(problem.poses[p][t:t + 1])
    d_ = jnp.asarray(d, dtype=float)
    out = []
    for side in (0, 1):
        f = margin_function(problem.mesh, side, th, problem.u, problem.dr, nb, hz)
        m_of = lambda x, f=f: f(d_, x)[0][0]
        den = np.asarray(f(d_, pose)[1][0])
        dm_dx = np.asarray(jax.jacfwd(m_of)(pose))[:, 0, :]  # (nb, POSE_DIM)
        scored = np.asarray(hz.use[p][t, side], dtype=bool) & (den >= hz.den_min)
        out.append(dm_dx[scored])
    stacked = np.concatenate(out)
    if len(stacked) != len(rows.W):
        raise RuntimeError(f"ping ({p}, {t}): {len(stacked)} scored horizon blocks, {len(rows.W)} rows")
    keep = rows.W > 0
    return np.sqrt(rows.W[keep])[:, None] * stacked[keep]


def match_pose_rows(problem: Problem, match: MatchAt, dS_dx: list[np.ndarray]) -> sp.csr_matrix:
    """Whitened rows of every matched cell in the poses (U, `n_pose_columns`), in the order of `ratio_match.cell_rows`.

    dS_dx: `objective.pose_jacobians` at the point the cells' rows are taken. The cells' rows are linear in the
    render's derivative, so they are `cell_rows` with dS/dx in place of the frozen depth Jacobian.
    """
    a = problem.ratio
    if a is None:
        raise ValueError("the problem has no ratio match")
    # one (2B, POSE_DIM) block per ping, its bins in the order (n, 2, B) arrays ravel, as `stacked_jacobian`
    blocks = [sp.csr_matrix(ping.reshape(-1, POSE_DIM)) for pass_ in dS_dx for ping in pass_]
    rows, _ = cell_rows(a, problem.temper, match, sp.csr_matrix(sp.block_diag(blocks)))
    return rows
