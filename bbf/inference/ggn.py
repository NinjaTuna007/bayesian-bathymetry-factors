r"""Generalised Gauss--Newton curvature of the log posterior as a sparse augmented matrix.

Variables, in order: depths :math:`d` (n), trend :math:`\beta` (1 for a constant mean), and one
:math:`u = \log\kappa` per ping-side (all passes, ping-major, port then starboard). Keeping :math:`u` as
variables (instead of eliminating them) gives the same Gauss--Newton step and Laplace marginal for :math:`d`,
while :math:`H` keeps :math:`d`--:math:`d` entries only between vertices that share a bin.

Each data term contributes :math:`G^\top I G`, with :math:`I` the Fisher information of its
likelihood in a scalar prediction and :math:`G` that prediction's derivative:

* ping bin :math:`b` (bins the ping factor scores): prediction :math:`\log\bar I_b`, Fisher
  :math:`L\,r_b` with :math:`r_b` the main component's responsibility,
  :math:`\partial\log\bar I_b/\partial S_b = e^u / (e^u S_b + N)`,
  :math:`\partial\log\bar I_b/\partial u = e^u S_b / (e^u S_b + N)`;
* the first-return and horizon factors: their own rows :math:`A` and weights :math:`W` on the depths;
* the ratio match (`Problem.ratio`, `bbf.match.ratio`): per cell, prediction :math:`\eta_v = \log \bar I_v`
  of each visit, Fisher :math:`\tau (\mathrm{diag}(k) - k k^\top / K)` with the held shapes :math:`k`, as rows
  :math:`A` and :math:`B` (`bbf.match.ratio.fisher_rows`) through :math:`\partial \bar I_b / \partial S_b = g_c(r_b) e^{u}`
  over all passes together. The gains :math:`u` it sees are held for the round
  (`objective.ratio_gains`), not the ping factor's variables, so it has no :math:`u` entries and
  :math:`H_{uu}` stays diagonal (`gauss_newton.predicted_gain` relies on that);

plus the prior's exact precision on :math:`(d, \beta)` and the Gaussian prior on each :math:`u`.
:math:`S` reaches :math:`d` through the per-ping-side Jacobians of `bbf.inference.jacobian`.
"""
import math

import numpy as np
import scipy.sparse as sp

from bbf.inference.objective import Problem
from bbf.match.ratio import fisher_rows
from bbf.ping.factor import background, bin_ranges, log_gain, log_gamma, predicted


def layout(problem: Problem) -> dict:
    """Offsets of each variable group in the augmented vector."""
    n = problem.mesh.n_vertices
    nb = problem.prior.n_beta
    n_u = sum(2 * len(p) for p in problem.poses)
    u0 = np.cumsum([0] + [2 * len(p) for p in problem.poses])[:-1] + n + nb
    return {"n": n, "beta": n, "n_beta": nb, "u": n + nb, "u_pass": u0, "size": n + nb + n_u}


def _offset(problem: Problem, p: int) -> np.ndarray:
    """Log transmit power (n,) of the pings of pass p; zeros without `Problem.kappa_offset`."""
    if problem.kappa_offset is None:
        return np.zeros(len(problem.poses[p]))
    return np.asarray(problem.kappa_offset[p], dtype=float)


def ping_weights(problem: Problem, S, u_hat, uses):
    r"""Per pass (n, 2, B): Fisher weight of each scored bin and the two derivatives of :math:`\log\bar I`."""
    th, dr = problem.theta, problem.dr
    r = np.asarray(bin_ranges(problem.n_bins, dr))
    out = []
    for p, (y, Sp, up, use) in enumerate(zip(problem.y, S, u_hat, uses, strict=True)):
        W, a, c = np.zeros_like(Sp), np.zeros_like(Sp), np.zeros_like(Sp)
        off = _offset(problem, p)[:, None]
        for side in (0, 1):
            st = th.at(side)
            Ib, Isp = (np.asarray(x) for x in predicted(Sp[:, side], up[:, side, None], th, side, dr, off))
            ys = np.where(y[:, side] > 0, y[:, side], 1.0)
            lm = math.log1p(-st.eps) + np.asarray(log_gamma(ys, th.L_ping, Ib))
            ls = math.log(st.eps) + np.asarray(log_gamma(ys, 1.0, Isp))
            resp = np.exp(lm - np.logaddexp(lm, ls))  # the main component's responsibility
            W[:, side] = np.where(use[:, side] & (y[:, side] > 0), problem.temper * th.L_ping * resp, 0.0)
            ek = np.exp(up[:, side])[:, None]
            den = ek * Sp[:, side] + np.asarray(background(th, side, r, off))
            a[:, side] = ek / den
            c[:, side] = ek * Sp[:, side] / den
        out.append((W, a, c))
    return out


def ratio_means_dI_dS(problem: Problem,
                       S: list[np.ndarray],
                       u_ratio: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    r"""Per pass (n, 2, B): the ratio match's predicted means :math:`\bar I_b` and their derivatives :math:`\partial \bar I_b / \partial S_b = g_c(r_b) e^u`, at the render S and gains u_ratio (n, 2) per pass."""
    nbin = problem.n_bins
    th, r = problem.theta, np.asarray(bin_ranges(nbin, problem.dr))
    Ibar, dI = [], []
    for p, (Sp, ur) in enumerate(zip(S, u_ratio, strict=True)):
        off = _offset(problem, p)[:, None]
        ib, di = np.zeros_like(Sp), np.zeros_like(Sp)
        for side in (0, 1):
            ib[:, side] = np.asarray(predicted(Sp[:, side], ur[:, side, None], th, side, problem.dr, off)[0])
            di[:, side] = np.exp(np.asarray(log_gain(r, th.at(side).gain_db)) + ur[:, side, None])  # :math:`g_c(r_b) e^u`
        Ibar.append(ib)
        dI.append(di)
    return Ibar, dI


def assemble(problem: Problem, J: list[list[list[sp.csr_matrix]]], S, u_hat, fr=None, hz=None, prior=None,
             u_ratio=None) -> sp.csc_matrix:
    r"""The augmented GGN matrix :math:`H` (size from `layout`), symmetric positive semidefinite plus priors.

    J[p][t][c]: the frozen Jacobian (B, n) of pass p, ping t, side c.
    S, u_hat: the data term's rendered intensities and :math:`\hat u` per pass (n, 2).
    prior: the depth prior whose precision goes in, default the problem's; e.g. the problem's with
    its heavy-tailed slope factor reweighted at the current depths (`bbf.prior.Prior.at`).
    fr: the first-return factor's rows A (m, n) and weights W (m,) (`value_and_grad`'s details),
    adding :math:`A^\top W A` to the depth block; hz: the same for the horizon factor.
    u_ratio: the ratio match's gains per pass (n, 2) (`value_and_grad`'s details), needed when the
    problem has one; its curvature :math:`\tau D^\top (A^\top A - B^\top B) D`, with :math:`D` the bins'
    :math:`\partial \bar I` (`bbf.match.ratio.fisher_rows`), goes through the Jacobians of all passes
    together. The rows are those of the held gains and shapes.
    """
    lay = layout(problem)
    size, n = lay["size"], lay["n"]
    pw = ping_weights(problem, S, u_hat, problem.uses())
    rows_i, rows_j, vals = [], [], []

    def add(Msp):
        Mc = Msp.tocoo()
        rows_i.append(Mc.row)
        rows_j.append(Mc.col)
        vals.append(Mc.data)

    nbin = problem.n_bins
    J_all = []  # per pass, for the ratio match's rows across passes
    std = np.array([problem.theta.at(side).log_kappa_std for side in (0, 1)])
    for p, (W, a, c) in enumerate(pw):
        # every bin of the pass as one row: ping-major, port then starboard, as the arrays (n, 2, B) ravel
        n_ps = 2 * len(problem.poses[p])
        Jp = sp.csr_matrix(sp.vstack([J[p][t][side] for t in range(n_ps // 2) for side in (0, 1)]))
        if Jp.get_shape()[1] != n:
            raise ValueError(f"Jacobian has {Jp.get_shape()[1]} columns, the problem {n} depths")
        w, a_, c_ = W.ravel(), a.ravel(), c.ravel()
        row = np.arange(len(w))
        J_all.append(Jp)
        ps = row // nbin  # ping-side of each row
        u0 = lay["u_pass"][p]
        # ping bins: d-d, d-u, u-u
        add(Jp.T @ sp.diags(w * a_**2) @ Jp)
        cross = sp.coo_matrix(Jp.T @ sp.csr_matrix((w * a_ * c_, (row, ps)), shape=(len(w), n_ps)))
        add(sp.coo_matrix((cross.data, (cross.row, cross.col + u0)), shape=(size, size)))
        add(sp.coo_matrix((cross.data, (cross.col + u0, cross.row)), shape=(size, size)))
        h_uu = np.bincount(ps, w * c_**2, n_ps) + np.tile(1.0 / std**2, n_ps // 2)
        add(sp.coo_matrix((h_uu, (u0 + np.arange(n_ps), u0 + np.arange(n_ps))), shape=(size, size)))
    if problem.ratio is not None and problem.ratio.n_units > 0:
        # ratio match: :math:`\tau D^\top (A^\top A - B^\top B) D` with D the bins' :math:`\partial \bar I`, through the Jacobians
        if u_ratio is None:
            raise ValueError("the problem has a ratio match: pass its gains u_ratio")
        Ibar, dI = ratio_means_dI_dS(problem, S, u_ratio)
        A, Bm = fisher_rows(Ibar, problem.ratio)
        A, Bm = math.sqrt(problem.temper) * A, math.sqrt(problem.temper) * Bm
        dIv = np.concatenate([x.ravel() for x in dI])
        Jst = sp.csr_matrix(sp.vstack(J_all))
        GA, GB = (A @ sp.diags(dIv)) @ Jst, (Bm @ sp.diags(dIv)) @ Jst
        add(GA.T @ GA)
        add(-(GB.T @ GB))
    # prior on (d, beta)
    Pr = (problem.prior if prior is None else prior).joint_precision().tocoo()
    add(sp.coo_matrix((Pr.data, (Pr.row, Pr.col)), shape=(size, size)))
    for rows in (fr, hz):
        if rows is not None:
            A, W = rows
            Hf = (A.T @ sp.diags(W) @ A).tocoo()
            add(sp.coo_matrix((Hf.data, (Hf.row, Hf.col)), shape=(size, size)))
    return sp.csc_matrix(sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows_i), np.concatenate(rows_j))),
                                       shape=(size, size)))
