r"""The factor graph of Ola's log posterior at one point, and what the step logic reads back from it.

Built afresh at every linearisation point, as Ola recomputes his rows every step: the prior (its slope
factor reweighted there), the reflectivity prior, one ping factor per ping on the frozen Jacobians, the
first-return and horizon factors, and one factor per matched cell of the ratio match. Each part's gradient
that its rows do not carry is collected here as remainders (`PosteriorGraph.remainder`), for the driver.
"""
from dataclasses import dataclass

import gtsam
import numpy as np
import scipy.sparse as sp

from bbf.inference.objective import DataTerm, Problem

from bbf_gtsam.depth_rows import DepthRowsFactor
from bbf_gtsam.first_return import first_return_graph
from bbf_gtsam.horizon import horizon_graph
from bbf_gtsam.jacobians import Jacobians
from bbf_gtsam.keys import B, LinearizationPoint, R
from bbf_gtsam.ratio_match import match_graph
from bbf_gtsam.ping import PingContext, PingFactor, insert_u, ping_graph
from bbf_gtsam.prior import insert_per_vertex, prior_graph, reflectivity_graph


@dataclass
class PosteriorGraph:
    """The factor graph at one point, its values, its u keys, and the gradient remainders the solve needs."""
    graph: gtsam.NonlinearFactorGraph
    values: gtsam.Values
    u_keys: list[int]
    depth_factors: list[DepthRowsFactor]
    ping_factors: list[PingFactor]
    match_remainder: np.ndarray  # (n,), zeros without matched cells

    def remainder(self, n: int, field: bool) -> tuple[np.ndarray, np.ndarray]:
        """Gradient in (d, xi) the factors' rows do not carry at the build point (`bbf_gtsam.depth_rows`, `PingFactor.remainder`, `bbf_gtsam.ratio_match`)."""
        rem = sum((f.remainder for f in self.ping_factors), np.zeros(2 * n if field else n))
        rem[:n] += sum((f.remainder for f in self.depth_factors), np.zeros(n)) + self.match_remainder
        return rem[:n], rem[n:]


def posterior_graph(problem: Problem,
                    J: Jacobians,
                    d: np.ndarray,
                    beta: np.ndarray,
                    xi: np.ndarray | None,
                    u_hat: list[np.ndarray],
                    term: DataTerm,
                    S0: list[np.ndarray] | None = None,
                    u_start: list[np.ndarray] | None = None) -> PosteriorGraph:
    r"""All factors of the log posterior at (d, :math:`\beta`, :math:`\xi`, :math:`\hat u`), with their gradient remainders there.

    u_hat: the log-gain modes at the point (the u values); term: Ola's compiled data term to evaluate with, warm when
    u_start is given (`PingContext.term`); u_start: where Ola's evaluation of this point started the modes (`LinearizationPoint`).
    """
    point = LinearizationPoint(np.asarray(d, float), None if xi is None else np.asarray(xi, float), u_start)
    ctx = PingContext(problem, point, term, J, S0)
    graph, ping_factors = ping_graph(ctx)
    graph.push_back(prior_graph(problem.prior))
    values = insert_per_vertex(gtsam.Values(), d)
    values.insert(B(0), np.atleast_1d(np.asarray(beta, float)))
    if problem.refl is not None:
        graph.push_back(reflectivity_graph(problem.refl))
        insert_per_vertex(values, xi, key=R)
    insert_u(values, ctx, u_hat)
    depth_factors: list[DepthRowsFactor] = []
    for present, build in ((problem.first_return, first_return_graph), (problem.horizon, horizon_graph)):
        if present is not None:
            g, fs = build(problem, point)
            graph.push_back(g)
            depth_factors += fs
    match_remainder = np.zeros(problem.mesh.n_vertices)
    terms = ctx.data_term_at(point.d, point.xi)
    if problem.ratio is not None and terms.match is not None:
        g, match_remainder = match_graph(problem,
                                         problem.ratio,
                                         point,
                                         ctx.match_rows_at,
                                         terms.match.dF_dS)
        graph.push_back(g)
    return PosteriorGraph(graph, values, ctx.u_keys(), depth_factors, ping_factors, match_remainder)


def linear_system(gfg: gtsam.GaussianFactorGraph,
                  values: gtsam.Values) -> tuple[sp.csr_matrix, np.ndarray, dict[int, slice]]:
    """Whitened (A, b) of a linearised graph, columns in sorted key order, and each key's column slice."""
    cols, at = {}, 0
    for k in sorted(gfg.keyVector()):
        dim = values.atVector(k).size
        cols[k] = slice(at, at + dim)
        at += dim
    ijs = gfg.sparseJacobian_()  # 1-based (row, column, value); the last column is b
    i, j, v = ijs[0].astype(int) - 1, ijs[1].astype(int) - 1, ijs[2]
    rhs = j == at
    n_rows = int(i.max()) + 1
    A = sp.csr_matrix((v[~rhs], (i[~rhs], j[~rhs])), shape=(n_rows, at))
    b = np.zeros(n_rows)
    np.add.at(b, i[rhs], v[rhs])
    return A, b, cols
