r"""The ping factor (with the shadow term and the shared reflectivity field) as a GTSAM CustomFactor.

One factor per ping, both sides, as `bbf.ping.factor.log_ping_factor`. It calls Ola's code for
everything: his data term `objective.data_term` (Laplace-marginal ping sides with their log-gain
modes warm-started from the u values, the dark-block shadow term and every switch of `Problem`)
on the render `objective.render`, evaluated once per point for all pings (`PingContext.at`); the
Fisher weights and shadow rows of `bbf.inference.ggn`; the frozen Jacobian of `bbf.inference.jacobian`.

The factor's linearisation is Ola's: with :math:`G_b = (a_b J_b,\, c_b)` the derivative of
:math:`\log \bar I_b` in (field, :math:`u`) and :math:`W_b` its Fisher weight, the rows are
:math:`A_b = W_b^{1/2} G_b`, so :math:`A^\top A` is his GGN block; the residuals are
:math:`r_b = -s_b / W_b^{1/2}` with :math:`s_b = (\partial F / \partial S)_b / a_b`, so
:math:`-A^\top r = J^\top \partial F/\partial S`, his gradient. One more row per side,
:math:`1/\mathrm{std}` on :math:`u`, is the prior of :math:`u` with the residual that zeroes the
gradient in :math:`u` (it sits at its mode). Each dark block :math:`j` is a row
:math:`\sum_{b \in j} \mathrm{coef}_b J_b` with residual 1 (`ggn.shadow_rows`).
:math:`\tfrac12\lVert r \rVert^2` is not :math:`-\log p`: the line search stays on Ola's
`objective.value` (docs/GTSAM-PORT.md).

The rows carry :math:`J_\text{frozen}^\top \partial F/\partial S`; Ola steps on the exact reverse-mode
gradient, so the factor computes, once at the point it is built, `PingFactor.remainder`: the exact
gradient in (d, :math:`\xi`) minus what the rows carry (zero where J was taken at the point), which
the driver adds through the damping rows (`bbf_gtsam.gauss_newton`).

The vertices a ping touches are fixed when the factor is built (the columns of the frozen J), as
Ola's loop fixes them per round. The render needs the depths everywhere, so the factor reads its own
keys from the values and the rest from a shared `LinearizationPoint`.
"""
import dataclasses
from dataclasses import dataclass

import gtsam
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from bbf.inference import ggn
from bbf.inference.objective import DataTerm, Problem, data_vjp, render

from bbf_gtsam.depth_rows import cap_residuals
from bbf_gtsam.jacobians import Jacobians, ping_jacobian, stacked_jacobian
from bbf_gtsam.keys import D, POSE_DIM, LinearizationPoint, R, U
from bbf_gtsam.ratio_match import MatchAt, cell_rows, match_at


@dataclass(frozen=True)
class DataTermAt:
    """Ola's data term at one point, per pass: renders S (n, 2, B), modes u_hat (n, 2), the ping factors' dF/dS (n, 2, B),
    the bins they score (`Problem.uses`, (n, 2, B)), and the ratio match (None without one), whose part of dF/dS is in
    `match.dF_dS`, not in `dF_dS`."""
    S: list[np.ndarray]
    u_hat: list[np.ndarray]
    dF_dS: list[np.ndarray]
    uses: list[np.ndarray]
    match: MatchAt | None


@dataclass
class PingContext:
    """What every factor of one graph shares: the problem, the linearisation point, Ola's data term, the frozen Jacobians
    J[p][t][c] (as `bbf.inference.loop.jacobians`) and the render S0 they were taken at (None: rows not rescaled), and
    the data term and the matched cells' rows at the last point asked for."""
    problem: Problem
    point: LinearizationPoint
    term: DataTerm  # Ola's compiled data term to evaluate with: cold, or warm when point.u_start is given (`data_term`)
    J: Jacobians
    S0: list[np.ndarray] | None = None
    _cached_at: tuple[bytes, bytes | None] | None = dataclasses.field(default=None, repr=False)
    _terms: DataTermAt | None = dataclasses.field(default=None, repr=False)
    _match_rows: tuple[sp.csr_matrix, np.ndarray] | None = dataclasses.field(default=None, repr=False)

    @property
    def field(self) -> bool:
        return self.problem.refl is not None

    def u_key(self, p: int, t: int, c: int) -> int:
        """Key of ping-side (p, t, c), numbered as `ggn.layout` orders the u's: pass-major, ping-major, port first."""
        off = sum(2 * len(x) for x in self.problem.poses[:p])
        return U(off + 2 * t + c)

    def u_keys(self) -> list[int]:
        """Every u key of the problem, in `u_key` order."""
        return [self.u_key(p, t, c) for p, x in enumerate(self.problem.poses) for t in range(len(x)) for c in (0, 1)]

    def data_term_at(self, d: np.ndarray, xi: np.ndarray | None) -> DataTermAt:
        r"""Ola's data term for every ping at (d, :math:`\xi`), log-gain modes warm from `point.u_start` (cold without), as Ola's evaluation at the point.

        Every ping factor of a linearisation asks at the same point, so the terms are computed once
        and kept until the point changes.
        """
        here = (np.asarray(d, float).tobytes(), None if xi is None else np.asarray(xi, float).tobytes())
        if here != self._cached_at or self._terms is None:
            pb, u0 = self.problem, self.point.u_start
            S = [np.asarray(s) for s in render(pb, d, None, xi if self.field else None)]
            u0_list = None if u0 is None else [jnp.asarray(x) for x in u0]
            (_, u_hats), gS = jax.value_and_grad(self.term, has_aux=True)([jnp.asarray(s) for s in S], u0_list)
            gS = [np.asarray(g) for g in gS]
            a = pb.ratio
            match = match_at(pb, a, S) if a is not None and a.n_units > 0 else None
            if match is not None:  # the match's own factors carry its part
                gS = [g - gm for g, gm in zip(gS, match.dF_dS, strict=True)]
            self._terms = DataTermAt(S, [np.asarray(x) for x in u_hats], gS, pb.uses(), match)
            self._cached_at = here
            self._match_rows = None
        return self._terms

    def match_rows_at(self, d: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
        """Every matched cell's rows and residuals (`ratio_match.cell_rows`) at full depths d, on the context's J and S0, kept with the data term at d."""
        terms = self.data_term_at(d, None)  # the ratio match replaces the field: no xi
        a = self.problem.ratio
        if a is None or terms.match is None:
            raise ValueError("the problem has no matched cells: build no match factors")
        if self._match_rows is None:
            self._match_rows = cell_rows(a, self.problem.temper, terms.match, stacked_jacobian(self.J, terms.S, self.S0))
        return self._match_rows


def _one_ping(pb: Problem, p: int, t: int) -> Problem:
    """The problem cut down to ping t of pass p, for `ggn.ping_weights`, `ggn.shadow_rows` and `data_vjp`; without the
    ratio match, whose assignment spans all pings (the ping's scored bins come from the whole problem's `uses`)."""
    return dataclasses.replace(pb,
                               ratio=None,
                               ratio_gain=None,
                               poses=[pb.poses[p][t:t + 1]],
                               y=[pb.y[p][t:t + 1]],
                               labels=[pb.labels[p][t:t + 1]],
                               valid=None if pb.valid is None else [pb.valid[p][t:t + 1]],
                               kappa_offset=None if pb.kappa_offset is None else [pb.kappa_offset[p][t:t + 1]])


@dataclass(frozen=True)
class PingRows:
    """One ping's rows at a point: field rows (m, nf), u rows (m, 2), residuals (m,), Ola's u_hat (2,), S (2, B), dF/dS (2, B),
    and the same rows in the ping's pose (m, 6) when `ping_rows` is given dS/dx (None otherwise)."""
    A_field: sp.csr_matrix
    A_u: np.ndarray
    r: np.ndarray
    u_hat: np.ndarray
    S: np.ndarray
    dF_dS: np.ndarray
    A_pose: np.ndarray | None = None


def ping_rows(ctx: PingContext,
              p: int,
              t: int,
              Jt: list[sp.csr_matrix],
              d: np.ndarray,
              xi: np.ndarray | None = None,
              S0: np.ndarray | None = None,
              dS_dx: np.ndarray | None = None) -> PingRows:
    r"""Rows and residuals of ping (p, t) at (d, :math:`\xi`), over the field columns and its two u's.

    Jt: the frozen Jacobians of its two sides, (B, nf) each. S0: the render Jt was taken at; with it
    the rows are rescaled by :math:`S/S_0`, as `ggn.assemble` does. dS_dx: the render's derivative in
    the ping's pose at this point, (2, B, 6) (`objective.pose_jacobians`); with it the rows are also
    returned in the pose (`PingRows.A_pose`), the same weights on dS/dx in place of J.
    """
    pb = ctx.problem
    n_bins = pb.n_bins
    terms = ctx.data_term_at(d, xi)
    S, u_hat, gS = terms.S[p][t], terms.u_hat[p][t], terms.dF_dS[p][t]
    one = _one_ping(pb, p, t)
    use = [terms.uses[p][t:t + 1]]  # the whole problem's: with the ratio match, its matched bins are out
    W, a, c = (x[0] for x in ggn.ping_weights(one, [S[None]], [u_hat[None]], use)[0])  # each (2, n_bins)
    Jp = ping_jacobian(Jt, S, S0)
    w, a_, c_, g_ = W.ravel(), a.ravel(), c.ravel(), gS.ravel()
    side_of = np.repeat([0, 1], n_bins)
    scored = np.flatnonzero(w > 0)
    sw = np.sqrt(w[scored])
    A_f = [sp.diags(sw * a_[scored]) @ Jp[scored]]
    dS_dx_bins = None if dS_dx is None else np.asarray(dS_dx).reshape(2 * n_bins, POSE_DIM)  # bins as Jp's rows
    A_pose = None if dS_dx_bins is None else [(sw * a_[scored])[:, None] * dS_dx_bins[scored]]
    A_u = [np.zeros((len(scored), 2))]
    A_u[0][np.arange(len(scored)), side_of[scored]] = sw * c_[scored]
    # a bin the spike component explains has next to no Fisher weight but a gradient: its pseudo-
    # residual runs to 1e75 and swamps the system; it keeps its row (H is Ola's) with residual 0,
    # and its gradient reaches the step through `remainder`
    r = [cap_residuals(-g_[scored] / (a_[scored] * sw))]
    # u's prior, one row per side, with the residual that makes the gradient in u zero
    std = np.array([pb.theta.at(side).log_kappa_std for side in (0, 1)])
    ru = np.array([-std[k] * np.sum(A_u[0][:, k] * r[0]) for k in (0, 1)])
    A_f.append(sp.csr_matrix((2, Jp.shape[1])))
    A_u.append(np.diag(1.0 / std))
    r.append(ru)
    if A_pose is not None:
        A_pose.append(np.zeros((2, POSE_DIM)))  # u's prior does not see the pose
    # with the horizon factor the data term leaves the dark-block shadow term out (objective.py:223), and
    # so does `ggn.assemble` (ggn.py:169); without it, one row per block (`ggn.shadow_blocks`): residual
    # 1 on the dark ones, 0 on the lit (empty) ones
    if pb.horizon is None:
        coef = ggn.shadow_rows(one, [S[None]], [u_hat[None]])[0][0]  # (2, n_bins)
        agg = ggn.shadow_blocks(coef, pb.theta.block)
        A_f.append(agg @ Jp)
        A_u.append(np.zeros((agg.shape[0], 2)))
        r.append((agg.getnnz(axis=1) > 0).astype(float))
        if A_pose is not None:
            A_pose.append(agg @ dS_dx_bins)
    return PingRows(sp.csr_matrix(sp.vstack(A_f)),
                    np.vstack(A_u),
                    np.concatenate(r),
                    u_hat,
                    S,
                    gS,
                    None if A_pose is None else np.vstack(A_pose))


class PingFactor:
    """Builds the CustomFactor of ping (p, t); keeps the field columns it touches fixed."""

    def __init__(self,
                 ctx: PingContext,
                 p: int,
                 t: int,
                 Jt: list[sp.csr_matrix],
                 S0: np.ndarray | None = None) -> None:
        self.ctx, self.p, self.t, self.Jt, self.S0 = ctx, p, t, Jt, S0
        n = ctx.problem.mesh.n_vertices
        cols = np.unique(np.concatenate([J.indices for J in Jt]))
        self.cols = cols
        self.field_keys = [D(int(j)) if j < n else R(int(j - n)) for j in cols]
        self.u_keys = [ctx.u_key(p, t, c) for c in (0, 1)]
        # the row count is fixed by the data (scored bins, dark valid blocks), not by the depths
        rows = ping_rows(ctx, p, t, Jt, ctx.point.d, ctx.point.xi, S0)
        self.n_rows = rows.A_field.shape[0]
        # the rows carry J_frozen^T dF/dS; Ola steps on the exact reverse-mode gradient, so the
        # difference at the build point (zero where J was taken there) is handed to the driver
        # chunk=1: `objective._chunks` pads every chunk to `Problem.chunk` pings, so one ping at the
        # problem's chunk (`Problem.chunk`, 32 by default) would cost 32 renders
        one = dataclasses.replace(_one_ping(ctx.problem, p, t), chunk=1)
        gd, _, gx = data_vjp(one, ctx.point.d, [rows.dF_dS[None]], None, ctx.point.xi)
        exact = np.concatenate([gd, gx]) if ctx.field else gd
        self.remainder = exact + rows.A_field.T @ rows.r

    def _full_point(self, values: gtsam.Values) -> tuple[np.ndarray, np.ndarray | None]:
        n = self.ctx.problem.mesh.n_vertices
        d = np.array(self.ctx.point.d, dtype=float)
        xi = None if self.ctx.point.xi is None else np.array(self.ctx.point.xi, dtype=float)
        for j, k in zip(self.cols, self.field_keys):
            if j < n:
                d[j] = values.atVector(k)[0]
            else:
                xi[j - n] = values.atVector(k)[0]
        return d, xi

    def error(self, this: gtsam.CustomFactor, values: gtsam.Values, H: list[np.ndarray] | None) -> np.ndarray:
        d, xi = self._full_point(values)
        rows = ping_rows(self.ctx, self.p, self.t, self.Jt, d, xi, self.S0)
        if len(rows.r) != self.n_rows:
            raise RuntimeError("ping factor changed its row count; rebuild the graph")
        if H is not None:
            Af = rows.A_field[:, self.cols].toarray()
            for i in range(len(self.cols)):
                H[i] = Af[:, [i]]
            H[len(self.cols)] = rows.A_u[:, [0]]
            H[len(self.cols) + 1] = rows.A_u[:, [1]]
        return rows.r

    def factor(self) -> gtsam.CustomFactor:
        return gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(self.n_rows),
                                  gtsam.KeyVector(self.field_keys + self.u_keys),
                                  self.error)


def ping_graph(ctx: PingContext) -> tuple[gtsam.NonlinearFactorGraph, list[PingFactor]]:
    """One PingFactor per ping of every pass, on the context's frozen Jacobians."""
    g, fs = gtsam.NonlinearFactorGraph(), []
    for p, poses in enumerate(ctx.problem.poses):
        for t in range(len(poses)):
            pf = PingFactor(ctx, p, t, ctx.J[p][t], None if ctx.S0 is None else ctx.S0[p][t])
            fs.append(pf)
            g.add(pf.factor())
    return g, fs


def insert_u(values: gtsam.Values, ctx: PingContext, u_hat: list[np.ndarray]) -> gtsam.Values:
    """Insert (or update) the log gains u_hat, per pass (n, 2), at their keys."""
    for p, up in enumerate(u_hat):
        for t in range(len(up)):
            for c in (0, 1):
                k, v = ctx.u_key(p, t, c), np.array([float(up[t, c])])
                if values.exists(k):
                    values.update(k, v)
                else:
                    values.insert(k, v)
    return values


__all__ = ["PingContext", "PingFactor", "PingRows", "DataTermAt", "insert_u", "ping_graph", "ping_rows"]
