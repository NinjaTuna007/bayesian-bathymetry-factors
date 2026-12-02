r"""The paper's navigation term: how the trajectory's uncertainty reaches the map (eq. consider_covariance).

With the trajectory held at the navigation estimate :math:`\bar x` of covariance :math:`\Sigma_x`, the map's
posterior is :math:`\mathcal{N}(\hat\theta(\bar x),\, H^{-1} + \mathrm{d}\theta/\mathrm{d}x\, \Sigma_x\,
(\mathrm{d}\theta/\mathrm{d}x)^\top)` with :math:`\mathrm{d}\theta/\mathrm{d}x = H^{-1} C` (the paper's
:math:`J(\bar x)`), the mode's first-order sensitivity to the trajectory, and :math:`C` the mixed second
derivative of the log posterior in the map :math:`\theta` (depths, mean, field, log gains) and the poses.
:math:`H` is the graph's generalized Gauss--Newton matrix :math:`A_\theta^\top A_\theta`, as in
`bbf_gtsam.laplace`, and :math:`C` its counterpart :math:`-A_\theta^\top A_\text{pose}` (`bbf_gtsam.pose_rows`).
In this module `J` is only ever the round's frozen Jacobians, as `laplace` takes them.

Not covered: the horizon factor (its labels' derivative in the pose is not taken; the functions raise),
free sonar parameters (no psi key, as in `laplace`).
"""
import numpy as np
import scipy.sparse as sp
from sksparse.cholmod import cho_factor

from bbf.inference.objective import Problem, data_term, pose_jacobians, value_and_grad

from bbf_gtsam.depth_rows import whitened_rows
from bbf_gtsam.first_return import first_return_rows
from bbf_gtsam.jacobians import Jacobians
from bbf_gtsam.keys import B, D, POSE_DIM, R
from bbf_gtsam.ping import ping_rows
from bbf_gtsam.pose_rows import first_return_pose_rows, match_pose_rows, n_pose_columns, pose_column
from bbf_gtsam.posterior import linear_system, posterior_graph

# a sigma_x eigenvalue below -PSD_TOL times the largest is an error, not rounding; above it, below zero is clipped
PSD_TOL = 1e-12


def _field_key(j: int, n: int) -> int:
    """Key of field column j: depth j, or log reflectivity j - n past the depths."""
    return D(j) if j < n else R(j - n)


def mixed_block(problem: Problem,
                J: Jacobians,
                d: np.ndarray,
                beta: np.ndarray,
                xi: np.ndarray | None = None) -> tuple[sp.csr_matrix, sp.csc_matrix, dict[int, slice]]:
    r"""C (n_theta, `n_pose_columns`), H (n_theta, n_theta) and each key's columns, at (d, :math:`\beta`, :math:`\xi`).

    The graph is `laplace`'s; C is every factor's rows in the map's columns times its rows in the poses, negated.
    """
    if problem.free_psi:
        raise NotImplementedError("free sonar parameters are not ported: the ping factor has no psi key")
    if problem.horizon is not None:
        raise NotImplementedError("the horizon factor's rows in the pose are not taken: build the problem without it")
    _, _, det = value_and_grad(problem, d, beta, xi=xi)
    post = posterior_graph(problem, J, d, beta, xi, det["u"], data_term(problem), u_start=None)  # as `laplace`
    if not post.ping_factors:
        raise ValueError("the problem has no pings: there is no trajectory to propagate")
    A, _, cols = linear_system(post.graph.linearize(post.values), post.values)
    n_theta, n = A.shape[1], problem.mesh.n_vertices
    n_pose = n_pose_columns(problem)
    dS_dx = pose_jacobians(problem, d, None, xi if problem.refl is not None else None)
    out = sp.csr_matrix((n_theta, n_pose))

    def scatter(block: np.ndarray, keys: list[int], first: int) -> sp.csr_matrix:
        """A (k, POSE_DIM) block, row i at key keys[i], columns from pose column first on, as an (n_theta, n_pose) matrix."""
        rows = np.repeat([cols[k].start for k in keys], POSE_DIM)
        cs = np.tile(np.arange(POSE_DIM) + first, len(keys))
        return sp.csr_matrix((block.ravel(), (rows, cs)), shape=(n_theta, n_pose))

    for pf in post.ping_factors:
        first = pose_column(problem, pf.p, pf.t)
        rows = ping_rows(pf.ctx, pf.p, pf.t, pf.Jt, d, xi, pf.S0, dS_dx[pf.p][pf.t])
        on = pf.cols  # the field columns the ping touches; its rows are zero elsewhere
        out += scatter(np.asarray(rows.A_field[:, on].T @ rows.A_pose), [_field_key(int(j), n) for j in on], first)
        out += scatter(rows.A_u.T @ rows.A_pose, pf.u_keys, first)
    if problem.first_return is not None:
        for p, poses in enumerate(problem.poses):
            for t in range(len(poses)):
                fr_rows = first_return_rows(problem, p, t, d)
                if not np.any(fr_rows.W > 0):
                    continue  # no first-return factor for this ping (`depth_graph`)
                on = np.unique(fr_rows.A[fr_rows.W > 0].indices)
                A_on, _ = whitened_rows(fr_rows, on)
                block = A_on.T @ first_return_pose_rows(problem, p, t, d, fr_rows)
                out += scatter(block, [D(int(j)) for j in on], pose_column(problem, p, t))
    ctx = post.ping_factors[0].ctx  # every factor of the graph shares one context (`posterior_graph`)
    terms = ctx.data_term_at(d, xi)
    if problem.ratio is not None and terms.match is not None:
        A_cells, _ = ctx.match_rows_at(d)  # depth columns only: the ratio match replaces the field
        depth_cols = np.array([cols[D(j)].start for j in range(n)])
        to_theta = sp.csr_matrix((np.ones(n), (depth_cols, np.arange(n))), shape=(n_theta, n))
        out += sp.csr_matrix(to_theta @ (A_cells.T @ match_pose_rows(problem, terms.match, dS_dx)))
    return -out, sp.csc_matrix(A.T @ A), cols


def mode_sensitivity(problem: Problem,
                     J: Jacobians,
                     d: np.ndarray,
                     beta: np.ndarray,
                     xi: np.ndarray | None = None) -> tuple[np.ndarray, dict[int, slice]]:
    r"""dtheta_dx :math:`= H^{-1} C` (n_theta, `n_pose_columns`) at the mode, dense, and each key's rows.

    The mode's shift per unit pose change, every pose column: a diagnostic for small problems. The covariance
    needs only the directions of :math:`\Sigma_x` (`navigation_covariance`).
    """
    C, H, cols = mixed_block(problem, J, d, beta, xi)
    dtheta_dx = cho_factor(H).solve(C.toarray())
    return dtheta_dx, cols


def navigation_covariance(problem: Problem,
                          J: Jacobians,
                          d: np.ndarray,
                          beta: np.ndarray,
                          sigma_x: np.ndarray,
                          xi: np.ndarray | None = None) -> dict[str, np.ndarray]:
    r"""Standard deviations of the navigation term at the mode: `sd_d` (n,), `sd_beta`, and `sd_xi` with the field.

    The keys are `laplace`'s; a vertex's total posterior variance is the sum of the two squares. sigma_x: the
    trajectory's covariance (`n_pose_columns` square), columns as `pose_rows`, positive semidefinite (a component
    the navigation does not drift, such as z, has zero rows). One factorization of H, then one solve per
    direction of trajectory error: the eigenvectors of sigma_x with nonzero variance, as the paper says.
    """
    n_pose = n_pose_columns(problem)
    sigma_x = np.asarray(sigma_x, dtype=float)
    if sigma_x.shape != (n_pose, n_pose):
        raise ValueError(f"sigma_x is {sigma_x.shape}, the problem's poses need ({n_pose}, {n_pose})")
    w, V = np.linalg.eigh(sigma_x)
    scale = max(float(w.max()), 0.0)
    if w.min() < -PSD_TOL * scale:
        raise ValueError(f"sigma_x is not positive semidefinite: eigenvalue {w.min():.3g} against largest {scale:.3g}")
    keep = w > PSD_TOL * scale  # directions with variance; eigh, not Cholesky: undrifted components are zero
    n = problem.mesh.n_vertices
    if not keep.any():  # no trajectory error: no navigation term, and nothing to build
        zero = {"sd_d": np.zeros(n), "sd_beta": np.zeros(np.atleast_1d(beta).size)}
        return zero | ({"sd_xi": np.zeros(n)} if problem.refl is not None else {})
    root = V[:, keep] * np.sqrt(w[keep])  # sigma_x = root root^T
    C, H, cols = mixed_block(problem, J, d, beta, xi)
    spread = cho_factor(H).solve(np.asarray(C @ root))  # dtheta_dx sigma_x^(1/2), one solve per kept direction
    var = np.sum(spread**2, axis=1)
    out = {"sd_d": np.sqrt([var[cols[D(i)].start] for i in range(n)]),
           "sd_beta": np.sqrt(var[cols[B(0)]])}
    if problem.refl is not None:
        out["sd_xi"] = np.sqrt([var[cols[R(i)].start] for i in range(n)])
    return out
