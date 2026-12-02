r"""Ola's Laplace step (`bbf.inference.laplace`) on the GTSAM graph: exact marginals instead of Monte Carlo.

At the mode, `gtsam.Marginals` of the undamped graph gives :math:`[H^{-1}]_{ii}` for every key from the
Bayes tree, the quantity Ola's Rao--Blackwellised Monte Carlo estimates. One `marginalCovariance`
call per key: fine on the test meshes, to be checked at 1e5 vertices.
"""
import gtsam
import numpy as np

from bbf.inference.objective import Problem, data_term, value_and_grad

from bbf_gtsam.jacobians import Jacobians
from bbf_gtsam.keys import B, D, R
from bbf_gtsam.posterior import posterior_graph


def laplace(problem: Problem,
            d: np.ndarray,
            beta: np.ndarray,
            J: Jacobians,
            xi: np.ndarray | None = None) -> dict[str, np.ndarray]:
    r"""Posterior standard deviations at the mode: `sd_d` (n,), `sd_beta`, and `sd_xi` (n,) with the field: his keys except H."""
    if problem.free_psi:
        raise NotImplementedError("free sonar parameters are not ported: the ping factor has no psi key")
    _, _, det = value_and_grad(problem, d, beta, xi=xi)
    post = posterior_graph(problem, J, d, beta, xi, det["u"], data_term(problem), u_start=None)  # cold, as value_and_grad above
    marg = gtsam.Marginals(post.graph, post.values)
    n = problem.mesh.n_vertices
    out = {"sd_d": np.sqrt([marg.marginalCovariance(D(i))[0, 0] for i in range(n)]),
           "sd_beta": np.sqrt(np.diag(marg.marginalCovariance(B(0))))}
    if problem.refl is not None:
        out["sd_xi"] = np.sqrt([marg.marginalCovariance(R(i))[0, 0] for i in range(n)])
    return out
