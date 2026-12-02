"""The GTSAM first-return and horizon factors against Ola's `first_return_term` and `horizon_term`."""
import gtsam
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from bbf import mesh as M
from bbf import ping as P
from bbf import prior as PR
from bbf.inference import objective as O
from bbf.ping import first_return
from bbf.ping import horizon
from bbf_gtsam import B, LinearizationPoint, insert_per_vertex, prior_graph
from bbf_gtsam.depth_rows import DepthRowsFactor
from bbf_gtsam.first_return import first_return_graph
from bbf_gtsam.horizon import horizon_graph
from gtsam_scene import DEPTH, DR, N_BINS, SONAR_Z, Ordering, level

# Ola's theta of tests/test_ping_horizon.py: high L, so the labels are clean
TH = P.Theta(noise=1e-7, L=10.0, eps=0.02, eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0, log_kappa_std=0.3)


def check_against_ola(pb: O.Problem,
                      graph: gtsam.NonlinearFactorGraph,
                      factors: list[DepthRowsFactor],
                      d: np.ndarray,
                      val: float,
                      grad: np.ndarray,
                      A: sp.csr_matrix,
                      W: np.ndarray,
                      ordering: Ordering) -> None:
    """GTSAM's depth block minus the prior's is A^T W A; its gradient plus the remainders is the prior's plus Ola's."""
    beta = np.atleast_1d(pb.prior.mu_beta)
    graph.push_back(prior_graph(pb.prior))
    vals = insert_per_vertex(gtsam.Values(), d)
    vals.insert(B(0), beta)
    n = pb.mesh.n_vertices
    Hg, eta = graph.linearize(vals).hessian(ordering(n))
    rem = sum(f.remainder for f in factors)
    H_ola = (A.T @ sp.diags(W) @ A).toarray()
    np.testing.assert_allclose(Hg[:n, :n] - pb.prior.joint_precision().toarray()[:n, :n], H_ola,
                               atol=1e-9 * np.abs(H_ola).max())
    np.testing.assert_allclose(np.ravel(eta)[:n] + rem, pb.prior.grad(d, beta)[0] + grad,
                               atol=1e-9 * np.abs(grad).max())
    assert sum(f.evaluate(d).value for f in factors) == pytest.approx(val, rel=1e-12)
    assert np.abs(rem).max() > 0  # the pruned entries carried outside the rows


@pytest.fixture(scope="module")
def mesh() -> M.Mesh:
    return M.build(-15.0, 15.0, -12.0, 12.0, h=1.0, origin=(0.0, 0.0))


def test_first_return_factor_matches_ola(mesh: M.Mesh, ordering: Ordering) -> None:
    rng = np.random.default_rng(1)
    d = DEPTH - 0.2 * mesh.vertices[:, 0] + 0.2 * rng.standard_normal(mesh.n_vertices)
    poses = [np.array([level(x, y) for x, y in rng.uniform(-4, 4, (5, 2))]), np.array([level(2.0, y) for y in (-2.0, 2.0)])]
    r0 = [np.full((5, 2), DEPTH + SONAR_Z) + 0.1 * rng.standard_normal((5, 2)), np.full((2, 2), DEPTH + SONAR_Z - 0.5)]
    r0[0][2, 1] = np.nan  # no echo
    r0[0][3, 0] = 4.0  # a fish: the uniform component
    fr = first_return.FirstReturn(r0)
    prior = PR.Prior(mesh, 4.0, 1.0, mu_beta=np.array([DEPTH]), Sigma_beta=np.array([[4.0]]))
    pb = O.Problem(mesh=mesh, prior=prior, theta=TH, poses=poses, y=[np.zeros((len(x), 2, N_BINS)) for x in poses],
                   labels=[np.ones((len(x), 2, N_BINS // TH.block), bool) for x in poses], u=P.u_grid(N_BINS, DR),
                   dr=DR, first_return=fr)
    graph, fs = first_return_graph(pb, LinearizationPoint(d))
    assert sum(f.n_rows for f in fs) == 13
    val, grad, A, W = first_return.first_return_term(mesh, d, poses, fr)
    check_against_ola(pb, graph, fs, d, val, grad, A, W, ordering)


def ridge(m: M.Mesh, a: float) -> np.ndarray:
    """Depths of a ridge of height a along y at x = 14, 1 m wide (sd), on a 20 m floor."""
    return DEPTH - a * np.exp(-((m.vertices[:, 0] - 14.0) ** 2) / (2 * 1.0**2))


def test_horizon_factor_matches_ola(ordering: Ordering) -> None:
    """Ola's ridge scene of tests/test_ping_horizon.py: two passes, shadow behind the ridge on starboard."""
    m = M.build(-45.0, 45.0, -10.0, 10.0, h=1.0, origin=(0.0, 0.0), z_ref=0.0)
    v = m.vertices
    u = P.u_grid(N_BINS, DR, du=0.05)
    rng = np.random.default_rng(0)
    poses = [np.stack([level(-6.0, y) for y in (-2.0, 0.0, 2.0)]), np.stack([level(4.0, y) for y in (-1.0, 1.0)])]
    ys, labels = [], []
    for x in poses:
        S = np.asarray(P.unit_intensities(m, jnp.asarray(ridge(m, 2.5)), x, TH, u, N_BINS, DR))
        y = rng.gamma(TH.L, (S + 1e-7) / TH.L)
        ys.append(y)
        labels.append(np.stack([[P.block_labels(y[t, c], TH, c, DR) for c in (0, 1)] for t in range(len(x))]))
    hz = horizon.Horizon(use=horizon.scored_blocks(labels, None, None, TH.block * DR))
    prior = PR.Prior(m, 4.0, 1.0, mu_beta=np.array([DEPTH]), Sigma_beta=np.array([[4.0]]))
    pb = O.Problem(mesh=m, prior=prior, theta=TH, poses=poses, y=ys, labels=labels, u=u, dr=DR, horizon=hz)
    d = ridge(m, 1.0) + 0.1 * np.sin(v[:, 1])
    graph, fs = horizon_graph(pb, LinearizationPoint(d))
    val, grad, A, W = horizon.horizon_term(m, d, poses, labels, TH, u, DR, hz)
    assert sum(f.n_rows for f in fs) == int((W > 0).sum())
    check_against_ola(pb, graph, fs, d, val, grad, A, W, ordering)
