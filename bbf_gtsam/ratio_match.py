r"""Ola's ratio match (`bbf.match.ratio`) as one GTSAM factor per matched cell.

Ola scores the bins of cells seen in several visits by :math:`\tau \sum_\text{cells} \log p(Y_{1..m})` inside
his data term, with predicted means :math:`\bar I_b` at held gains, and gives it the GGN block
:math:`\tau D^\top (A^\top A - B^\top B) D` (`fisher_rows`, `ggn.assemble`), which in the visits' log means
:math:`\eta_v = \log \bar I_v` is the Fisher information :math:`\mathrm{diag}(k) - k k^\top / K` of each cell.
Its square root needs no factorization: with :math:`w = k / K` over the cell's visits,
:math:`\bigl(\mathrm{diag}(\sqrt k)(I - \mathbf 1 w^\top)\bigr)^\top \bigl(\mathrm{diag}(\sqrt k)(I - \mathbf 1 w^\top)\bigr)
= \mathrm{diag}(k) - k k^\top / K`, and in Ola's rows that is
:math:`A - \mathrm{diag}(\sqrt{k_v / K_{c(v)}})\, B_{c(v)}` (row v of A less its cell's row of B, scaled). So a cell
of :math:`m` visits is one factor of :math:`m` rows, :math:`\sqrt\tau (A - \ldots) D J`, through the frozen Jacobians.
Its residuals :math:`r_v = -\sqrt\tau\, s_v / \sqrt{k_v}`, with :math:`s_v = \partial \log p / \partial \eta_v`, give
:math:`-A^\top r` = the gradient, because :math:`\sum_v s_v = 0` when the shapes are held (a common scale of the cell
is free).

:math:`s_v` is read off Ola's own `log_ratio_match` by JAX: :math:`s_v = \sum_{b \in v} \bar I_b\, \partial \log p / \partial \bar I_b`.
Whatever the rows do not carry (the frozen J, moving shapes, capped residuals) is the match's gradient remainder,
computed once where the graph is built, as the ping factors' (`bbf_gtsam.gauss_newton`).
"""
from collections.abc import Callable
from dataclasses import dataclass

import gtsam
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from bbf.inference import ggn
from bbf.inference.objective import Problem, data_vjp, ratio_gains_used
from bbf.match.ratio import RatioAssignment, fisher_rows, log_ratio_match, visit_shapes
from bbf_gtsam.depth_rows import cap_residuals
from bbf_gtsam.keys import D, LinearizationPoint


@dataclass(frozen=True)
class MatchAt:
    r"""Ola's ratio match at one render.

    means: per pass (n, 2, B), the predicted means :math:`\bar I_b`; dI_dS (bins,): :math:`\partial \bar I_b / \partial S_b`, passes
    raveled in order; shape, score (U,): per visit :math:`k_v` and :math:`s_v = \partial \log p / \partial \eta_v`; dF_dS: per pass
    (n, 2, B), the match's part of the data term's gradient in S (temper included).
    """
    means: list[np.ndarray]
    dI_dS: np.ndarray
    shape: np.ndarray
    score: np.ndarray
    dF_dS: list[np.ndarray]


def match_at(problem: Problem, a: RatioAssignment, S: list[np.ndarray]) -> MatchAt:
    """The ratio match a of `problem` at the render S per pass (n, 2, B), from Ola's functions."""
    if a.n_units == 0:
        raise ValueError("the assignment has no matched cells: build no match factors")
    means, dI_dS = ggn.ratio_means_dI_dS(problem, S, ratio_gains_used(problem, S))
    g_means = jax.grad(lambda I: log_ratio_match(I, a))([jnp.asarray(x) for x in means])
    visit = np.concatenate([np.asarray(u).ravel() for u in a.unit])
    I = np.concatenate([x.ravel() for x in means])
    g = np.concatenate([np.asarray(x).ravel() for x in g_means])
    on = visit >= 0
    # Ola's shapes: held for the round, or (shape None) the ones `fisher_rows` takes from the means
    shape = np.asarray(a.shape, float) if a.shape is not None else visit_shapes(means, a, 0.0)
    score = np.bincount(visit[on], I[on] * g[on], a.n_units)
    dF_dS = [problem.temper * np.asarray(gm) * di for gm, di in zip(g_means, dI_dS, strict=True)]
    return MatchAt(means, np.concatenate([x.ravel() for x in dI_dS]), shape, score, dF_dS)


def visits_by_cell(a: RatioAssignment) -> list[np.ndarray]:
    """The visits of each matched cell, cell by cell."""
    order = np.argsort(a.unit_cell, kind="stable")
    return np.split(order, np.searchsorted(a.unit_cell[order], np.arange(1, a.n_cells)))


def cell_rows(a: RatioAssignment, temper: float, m: MatchAt, J_all: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    """Whitened rows (U, nf) of every matched cell's factor, one per visit, and their residuals (U,), from Ola's `fisher_rows`."""
    A, B = fisher_rows(m.means, a)  # in the bins' means
    K = np.bincount(a.unit_cell, m.shape, a.n_cells)
    root = A - sp.diags(np.sqrt(m.shape / K[a.unit_cell])) @ B[a.unit_cell]  # diag(sqrt k)(I - 1 w^T) d eta / d I
    t = np.sqrt(temper)
    rows = sp.csr_matrix(t * (root @ sp.diags(m.dI_dS) @ J_all))
    return rows, cap_residuals(-t * m.score / np.sqrt(m.shape))


class CellFactor:
    """Builds the CustomFactor of one matched cell: its visits' rows of `cell_rows` on the depths they touch.

    rows_at(d): every cell's rows and residuals at full depths d (`PingContext.match_rows_at`).
    """

    def __init__(self,
                 rows_at: Callable[[np.ndarray], tuple[sp.csr_matrix, np.ndarray]],
                 point: LinearizationPoint,
                 visits: np.ndarray) -> None:
        self.rows_at, self.point, self.visits = rows_at, point, visits
        A, _ = rows_at(point.d)
        self.cols = np.unique(A[visits].indices)
        self.keys = [D(int(j)) for j in self.cols]

    def _depths(self, values: gtsam.Values) -> np.ndarray:
        d = np.array(self.point.d, dtype=float)
        for j, k in zip(self.cols, self.keys):
            d[j] = values.atVector(k)[0]
        return d

    def error(self, this: gtsam.CustomFactor, values: gtsam.Values, H: list[np.ndarray] | None) -> np.ndarray:
        A, r = self.rows_at(self._depths(values))
        if H is not None:  # entries on vertices outside `cols` (only away from the build point) are left out
            Ac = A[self.visits][:, self.cols].toarray()
            for i in range(len(self.cols)):
                H[i] = Ac[:, [i]]
        return r[self.visits]

    def factor(self) -> gtsam.CustomFactor:
        return gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(len(self.visits)), gtsam.KeyVector(self.keys), self.error)


def match_graph(problem: Problem,
                a: RatioAssignment,
                point: LinearizationPoint,
                rows_at: Callable[[np.ndarray], tuple[sp.csr_matrix, np.ndarray]],
                dF_dS: list[np.ndarray]) -> tuple[gtsam.NonlinearFactorGraph, np.ndarray]:
    """One `CellFactor` per matched cell of a at point, and the match's gradient remainder in d (n,) there.

    rows_at(d): every cell's rows and residuals at full depths d; dF_dS: the match's gradient in S at point (`MatchAt`).
    """
    A, r = rows_at(point.d)
    exact = data_vjp(problem, point.d, dF_dS)
    remainder = exact + A.T @ r  # the exact gradient minus the rows' -A^T r
    g = gtsam.NonlinearFactorGraph()
    for visits in visits_by_cell(a):
        cell = CellFactor(rows_at, point, visits)
        if len(cell.keys):  # a cell whose frozen rows touch no depth carries nothing (its rows are 0 in A^T r too)
            g.add(cell.factor())
    return g, remainder
