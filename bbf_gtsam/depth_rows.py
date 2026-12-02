r"""Depth-only factors (first return, horizon) as GTSAM CustomFactors built from Ola's GGN rows.

Ola's geometric terms return, per scored row :math:`i` (a ping-side's first echo, a range block's
label), a scalar prediction's derivative :math:`a_i = \partial m_i / \partial d`, its Fisher weight
:math:`W_i`, and the exact gradient of the term in :math:`d`. With :math:`s_i` the derivative of row
:math:`i`'s log-likelihood in its prediction, the factor's rows are :math:`\sqrt{W_i}\, a_i` with
residual :math:`-s_i / \sqrt{W_i}`, so :math:`A^\top A = \sum_i W_i a_i a_i^\top` (his GGN block) and
:math:`-A^\top r = \sum_i s_i a_i`.

Ola prunes each row's tiny entries (`row_tol`) to keep the GGN sparse, but keeps them in the
gradient. A least-squares row cannot carry gradient without curvature, so the factor keeps his
pruned rows (same sparsity, same :math:`H`) and hands the rest of the gradient,
:math:`\nabla_d - \sum_i s_i a_i^{\text{pruned}}`, to the driver as `remainder`: a vector over the
vertices that the driver adds to the right-hand side of each vertex's damping row
(`bbf_gtsam.gauss_newton`), which adds no fill. Rows with :math:`W_i = 0` carry their gradient
the same way.

The factor's keys are the vertices of its pruned rows at the point it is built, and `remainder` is
computed there, once. The driver rebuilds the factors at every linearisation point, as Ola
recomputes the rows every step; evaluated elsewhere, row entries on other vertices are left out of
the Jacobian.
"""
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import gtsam
import numpy as np
import scipy.sparse as sp

from bbf.inference.objective import Problem

from bbf_gtsam.keys import D, LinearizationPoint

# largest pseudo-residual a row keeps: a row with almost no weight but a gradient would need a
# residual of up to 1e75, which drowns the rest of the system in rounding; such a row keeps its
# curvature with residual 0, and its gradient goes to `remainder`, so the step is unchanged
MAX_RESIDUAL = 1e4


def cap_residuals(r: np.ndarray) -> np.ndarray:
    """r with every entry beyond `MAX_RESIDUAL` set to 0 (its row keeps its curvature; its gradient goes to the remainder)."""
    return np.where(np.abs(r) > MAX_RESIDUAL, 0.0, r)


@dataclass(frozen=True)
class DepthRows:
    """One evaluation of a depth-only term: Ola's value, gradient (n,), pruned rows A (m, n), weights W (m,), and s (m,)."""
    value: float
    grad: np.ndarray
    A: sp.csr_matrix
    W: np.ndarray
    s: np.ndarray


def whitened_rows(rows: DepthRows, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whitened rows on the columns cols (m, k) and their residuals (m,), over the rows with weight; residuals capped at `MAX_RESIDUAL`."""
    scored = rows.W > 0
    sw = np.sqrt(rows.W[scored])
    r = cap_residuals(-rows.s[scored] / sw)
    return (sp.diags(sw) @ sp.csr_matrix(rows.A[scored])[:, cols]).toarray(), r


class DepthRowsFactor:
    """Builds the CustomFactor of one depth-only term; `evaluate(d)` returns its `DepthRows` at full depths d.

    point: the shared current point (`keys.LinearizationPoint`): the depths of the vertices the factor
    does not own, and the build point. `remainder`: the gradient in d the rows do not carry, at the build point; the
    graph is linearised there, and rebuilt for every new point.
    """

    def __init__(self, evaluate: Callable[[np.ndarray], DepthRows], point: LinearizationPoint) -> None:
        self.evaluate, self.point = evaluate, point
        rows = evaluate(point.d)
        scored = rows.W > 0
        self.n_rows = int(scored.sum())
        self.cols = np.unique(rows.A[scored].indices)
        self.keys = [D(int(j)) for j in self.cols]
        # everything the rows do not carry: pruned entries, rows without weight or with a capped residual
        A, r = whitened_rows(rows, self.cols)
        carried = np.zeros(len(point.d))
        carried[self.cols] = -A.T @ r
        self.remainder = rows.grad - carried

    def _depths(self, values: gtsam.Values) -> np.ndarray:
        d = np.array(self.point.d, dtype=float)
        for j, k in zip(self.cols, self.keys):
            d[j] = values.atVector(k)[0]
        return d

    def error(self, this: gtsam.CustomFactor, values: gtsam.Values, H: list[np.ndarray] | None) -> np.ndarray:
        rows = self.evaluate(self._depths(values))
        if int((rows.W > 0).sum()) != self.n_rows:
            raise RuntimeError("depth factor changed its row count; rebuild the graph at this point")
        # row entries on vertices outside `cols` (only away from the build point) are left out
        A, r = whitened_rows(rows, self.cols)
        if H is not None:
            for i in range(len(self.cols)):
                H[i] = A[:, [i]]
        return r

    def factor(self) -> gtsam.CustomFactor:
        return gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(self.n_rows), gtsam.KeyVector(self.keys), self.error)


def depth_graph(problem: Problem,
                point: LinearizationPoint,
                rows: Callable[[Problem, int, int, np.ndarray], DepthRows]) -> tuple[gtsam.NonlinearFactorGraph,
                                                                                    list[DepthRowsFactor]]:
    """One factor per ping, rows(problem, p, t, d) its `DepthRows`; all factors are returned for their remainders, only those with rows go in the graph."""
    g, fs = gtsam.NonlinearFactorGraph(), []
    for p, poses in enumerate(problem.poses):
        for t in range(len(poses)):
            f = DepthRowsFactor(partial(rows, problem, p, t), point)
            fs.append(f)
            if f.n_rows:  # a ping with no weighted row is no factor, but its gradient still counts
                g.add(f.factor())
    return g, fs
