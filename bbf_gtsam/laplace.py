r"""Ola's Laplace step (`bbf.inference.laplace`) on the GTSAM graph: exact marginals instead of Monte Carlo.

At the mode, `gtsam.Marginals` of the undamped graph gives :math:`[H^{-1}]_{ii}` for every key from the
Bayes tree, the quantity Ola's Rao--Blackwellized Monte Carlo estimates. One `marginalCovariance`
call per key: fine on the test meshes, to be checked at 1e5 vertices.
"""
import gtsam
import numpy as np
import scipy.sparse as sp

from bbf.inference.objective import Problem, data_term, value_and_grad
from bbf_gtsam.jacobians import Jacobians
from bbf_gtsam.keys import B, D
from bbf_gtsam.posterior import linear_system, ola_order, posterior_graph


def laplace(problem: Problem,
            d: np.ndarray,
            beta: np.ndarray,
            J: Jacobians,
            n_samples: int = 0,
            rng: object = None) -> dict:
    r"""Posterior standard deviations at the mode, `sd_d` (n,) and `sd_beta`, with the precision `H` (undamped, in Ola's
    `ggn.layout`) and `free`, the mask of its rows that are unknowns (all): Ola's keys.

    n_samples, rng: Ola's Monte Carlo settings, taken so `bbf.inference.loop.infer` can call either; unused, the
    marginals are exact.
    """
    _, _, det = value_and_grad(problem, d, beta)
    post = posterior_graph(problem, J, d, beta, det["u"], data_term(problem), u_start=None)  # cold, as value_and_grad above
    marg = gtsam.Marginals(post.graph, post.values)
    n = problem.mesh.n_vertices
    A, _, cols = linear_system(post.graph.linearize(post.values), post.values)
    perm = ola_order(problem, cols, post.u_keys)
    H = sp.csc_matrix((A.T @ A)[perm][:, perm])
    return {"sd_d": np.sqrt([marg.marginalCovariance(D(i))[0, 0] for i in range(n)]),
            "sd_beta": np.sqrt(np.diag(marg.marginalCovariance(B(0)))),
            "H": H,
            "free": np.ones(H.get_shape()[0], bool)}
