r"""Ola's inner Gauss--Newton loop (`bbf.inference.gauss_newton`) with GTSAM owning the graph and the solve.

Every step builds the factor graph of the log posterior at the current point (`bbf_gtsam.posterior`),
linearizes it, and solves the damped system by GTSAM's elimination. The step logic is Ola's: the
damping diagonal with its step-limit floor, :math:`\lambda` raised until the largest step is inside
`D_MAX_STEP`, acceptance on his exact log posterior `objective.value`, :math:`\lambda` following the
ratio of the actual gain to his `predicted_gain`, the log gains :math:`u` reset to their modes
:math:`\hat u` after every step, his coarse step on every other iteration (`coarse`, one spacing or a
ladder of them taken in turn), and a new ratio assignment after every accepted step (`reassign`). His step
limit, `predicted_gain`, `coarse_basis`, `coarse_step`, `cap_coarse_step` and `halve_until_ascent` are
imported; the constants he writes inline are repeated here, each with the line of his it mirrors, and have
to follow his by hand.

The linear system is read back from GTSAM (`posterior.linear_system`) only for what the step logic
needs besides the solve: the diagonal of :math:`H`, the gradient, and :math:`H` for the predicted gain
and the coarse step. The coarse step's reduced system :math:`Q^\top H Q` is Ola's own solve on that
:math:`H`, permuted into his layout: a dense coupling of whole patches of seabed, not a factor graph.
The part of the exact gradient the factors' rows do not carry (`PosteriorGraph.remainder`) enters the
solve through the damping: each key's damping row :math:`\sqrt{\lambda D_k}` gets the right-hand side
:math:`\text{rem}_k / \sqrt{\lambda D_k}`, which adds :math:`\text{rem}_k` to the gradient and nothing to
the curvature, and adds no fill.
"""
import time
from collections.abc import Callable, Sequence

import gtsam
import numpy as np
import scipy.sparse as sp
from sksparse.cholmod import CholmodNotPositiveDefiniteError

from bbf.inference import ggn
from bbf.inference.gauss_newton import (
    D_MAX_STEP,
    cap_coarse_step,
    coarse_basis,
    coarse_step,
    halve_until_ascent,
    predicted_gain,
)
from bbf.inference.objective import Problem, data_term, value, value_and_grad
from bbf_gtsam.jacobians import Jacobians
from bbf_gtsam.keys import B, D
from bbf_gtsam.posterior import linear_system, ola_order, posterior_graph

# Ola's inline constants, mirrored (bbf/inference/gauss_newton.py); a drift from his shows in
# tests_gtsam/test_gtsam_gauss_newton.py::test_iterates_are_ola_iterates, which holds lambda to rtol 1e-12
DIAG_FLOOR = 1e-12  # line 185: floor on the damping diagonal, so a variable no factor curves is still damped
REACH_RATIO = 2.0  # line 186: a vertex the data reach has more than this times the prior's curvature
SOLVES_PER_TRY = 6  # line 214: inner loop bound, 6 * max_tries
LAM_UP_INDEFINITE = 10.0  # line 221: lambda factor after an indefinite system
LAM_MAX = 1e8  # line 225: above it the step-limit loop stops raising lambda
LAM_UP_NEAR, LAM_UP_FAR, FAR_OVER_LIMIT = 2.0, 4.0, 4.0  # line 226: lambda factor when the step is over the limit by < or >= FAR_OVER_LIMIT
LAM_UP_REJECT = 4.0  # line 236: lambda factor after a rejected step
RHO_LOW, RHO_HIGH = 0.25, 0.75  # lines 254, 256: gain ratios that raise or lower lambda
LAM_UP_POOR, LAM_DOWN, LAM_MIN = 4.0, 3.0, 1e-8  # lines 255, 257

Relin = Callable[[np.ndarray], Jacobians]  # Ola's relin(d) -> J
Reassign = Callable[[Problem, np.ndarray, list[np.ndarray], list[np.ndarray]], Problem]  # Ola's reassign(problem, d, S, fp)
History = list[dict[str, float]]


def _vector(delta: gtsam.VectorValues, cols: dict[int, slice]) -> np.ndarray:
    out = np.zeros(max(s.stop for s in cols.values()))
    for k, s in cols.items():
        out[s] = delta.at(k)
    return out


def _u_layout(cols: dict[int, slice], u_keys: list[int]) -> dict[str, int]:
    """Ola's `ggn.layout` entries `predicted_gain` reads: the u block is the columns u..size, and must be contiguous."""
    starts = sorted(cols[k].start for k in u_keys)
    size = max(s.stop for s in cols.values())
    if starts != list(range(starts[0], starts[0] + len(starts))) or starts[-1] + 1 != size:
        raise RuntimeError("the u keys are not the last contiguous columns: predicted_gain would read the wrong block")
    return {"u": starts[0], "size": size}


def _is_indefinite(err: RuntimeError) -> bool:
    """GTSAM's IndeterminantLinearSystemException reaches Python as a RuntimeError with this message."""
    return "Indeterminant linear system" in str(err)


def gauss_newton(problem: Problem,
                 d: np.ndarray,
                 beta: np.ndarray,
                 J: Jacobians,
                 max_iter: int = 10,
                 tol: float = 1e-5,
                 lam: float = 1e-3,
                 max_tries: int = 10,
                 relin: Relin | None = None,
                 coarse: float | Sequence[float] | None = None,
                 reassign: Reassign | None = None,
                 log: Callable[[str], None] = print) -> tuple[np.ndarray, np.ndarray, History]:
    r"""Ola's `gauss_newton` on the GTSAM graph; same arguments, same returns (d, :math:`\beta`, history)."""
    F, Fw = data_term(problem), data_term(problem, warm=True)  # Fw warm-starts the log-kappa modes
    n = problem.mesh.n_vertices
    lay_ola = ggn.layout(problem)
    d, beta = np.asarray(d, float).copy(), np.atleast_1d(np.asarray(beta, float)).copy()
    ell, _, det = value_and_grad(problem, d, beta, F)
    if not np.isfinite(ell):
        raise FloatingPointError(f"log posterior is {ell} at the start")
    u_start = None  # the modes Ola's last evaluation started from: none (cold) at the start
    prior_diag = problem.prior.joint_precision().diagonal()[:n]  # Ola's: the unweighted prior, once
    spacings = [] if coarse is None else [float(c) for c in np.atleast_1d(coarse)]
    ladder = [coarse_basis(problem.mesh, c) for c in spacings]  # Ola's: one basis per spacing, taken in the order given
    d_keys = [D(i) for i in range(n)]
    history: History = [{"ell": ell, "lam": lam, "step": 0.0, "time": 0.0}]
    log(f"  GN (GTSAM) start: ell = {ell:.1f}")
    for it in range(max_iter):
        t0 = time.time()
        post = posterior_graph(problem, J, d, beta, det["u"], F if u_start is None else Fw, u_start)
        gfg = post.graph.linearize(post.values)
        A, b, cols = linear_system(gfg, post.values)
        lay = _u_layout(cols, post.u_keys)
        H = sp.csr_matrix(A.T @ A)
        di = np.array([cols[k].start for k in d_keys])
        bc = cols[B(0)]
        rem = np.zeros(A.get_shape()[1])  # per column: the gradient the rows do not carry; the solve gets it through the damping rows
        rem[di] = post.remainder(n)
        g = A.T @ b + rem
        scale = np.maximum(H.diagonal(), DIAG_FLOOR)
        reach = scale[di] > REACH_RATIO * prior_diag  # vertices the data reach
        typical = np.median(scale[di][reach]) if reach.any() else 0.0
        scale[di] = np.maximum(np.maximum(scale[di], typical), np.abs(g[di]) / D_MAX_STEP)
        accepted, new, pred, trial, kind, note = False, ell, 0.0, {}, "GN", ""
        dd, db = np.zeros(n), np.zeros_like(beta)
        spacing = 0.0
        if ladder and it % 2 == 0:  # Ola's coarse step: whole patches of seabed move together
            k = (it // 2) % len(ladder)
            P, spacing = ladder[k], spacings[k]
            perm = ola_order(problem, cols, post.u_keys)
            try:
                delta_ola = coarse_step(H[perm][:, perm], g[perm], P, lay_ola)
            except CholmodNotPositiveDefiniteError:
                delta_ola = None
            if delta_ola is not None:
                delta = np.zeros_like(g)
                delta[perm] = delta_ola
                delta, note = cap_coarse_step(delta, di, reach)

                def trial_of(step: np.ndarray) -> tuple[float, float]:  # called within this iteration only
                    return (value(problem, d + step[di], beta + step[bc], Fw, u0=det["u"], keep=trial,  # noqa: B023
                                  footprints=reassign is not None),
                            predicted_gain(H, g, step, lay))  # noqa: B023

                step, new, pred = halve_until_ascent(delta, ell, trial_of)
                if step is not None:
                    accepted, kind = True, "coarse"
                    dd, db = step[di], step[bc]
        used_lam = lam
        tries = 0  # rejected steps; raising lambda into the limits does not count
        for _ in range(SOLVES_PER_TRY * max_tries):
            if accepted or tries >= max_tries:
                break
            damped = gfg.clone()
            for k, s in cols.items():
                root = np.sqrt(lam * scale[s])
                damped.add(gtsam.JacobianFactor(k, np.diag(root), rem[s] / root, gtsam.noiseModel.Unit.Create(s.stop - s.start)))
            try:
                delta = _vector(damped.optimize(), cols)
            except RuntimeError as err:
                if not _is_indefinite(err):
                    raise
                lam *= LAM_UP_INDEFINITE  # treat as a rejected step: more damping
                tries += 1
                continue
            big = float(np.max(np.abs(delta[di]))) / D_MAX_STEP
            if big > 1.0 and lam < LAM_MAX:  # outside the step limit: damp more, not a rejection
                lam *= LAM_UP_NEAR if big < FAR_OVER_LIMIT else LAM_UP_FAR
                continue
            dd, db = delta[di], delta[bc]
            pred = predicted_gain(H, g, delta, lay)
            new = value(problem, d + dd, beta + db, Fw, u0=det["u"], keep=trial, footprints=reassign is not None)
            if not np.isfinite(new):
                log(f"  GN {it}: non-finite trial value at lambda = {lam:.1e}; damping more")
            elif new > ell:
                accepted = True
                break
            lam *= LAM_UP_REJECT
            tries += 1
        if not accepted:
            log(f"  GN {it}: no ascent with lambda up to {lam:.1e}; stopping")
            break
        d, beta = d + dd, beta + db
        gain = new - ell
        rho = gain / pred if pred > 0 else np.nan
        if relin is not None:
            J = relin(d)
        if reassign is not None:  # Ola's new ratio assignment at the accepted depths, from the trial's own render
            problem = reassign(problem, d, trial["S"], trial["fp"])
            F, Fw = F.rebind(problem), Fw.rebind(problem)
        # Ola's evaluation here warm-starts the log-gain modes from the last point's for a few Newton
        # steps; the graph's data term must start from the same modes, or on a multimodal ping-side it
        # lands on another mode and the gradient is another one (seen: 2x at one vertex)
        u_start = det["u"]
        ell, _, det = value_and_grad(problem, d, beta, Fw, u0=u_start, S=trial["S"])
        jump = ell - new  # the change of objective the new assignment makes at the same point (0 without one)
        used = lam
        if kind == "coarse":  # the damping belongs to the full step
            lam = used_lam
        elif rho < RHO_LOW:  # the model overpromised: trust it less
            lam *= LAM_UP_POOR
        elif rho > RHO_HIGH:  # the model held: trust it more
            lam = max(lam / LAM_DOWN, LAM_MIN)
        step_m = float(np.max(np.abs(dd)))
        history.append({"ell": ell, "lam": used, "step": step_m, "time": time.time() - t0,
                        "gain": gain, "pred": pred, "rho": rho, "data": det["data"],
                        "first_return": det["first_return_value"]})
        extra = ""
        if kind == "coarse":  # as Ola logs it
            extra += f", coarse {spacing:g} m, rms dd {float(np.sqrt(np.mean(dd**2))):.3f} m{note}"
        if reassign is not None:
            extra += f", reassigned ({jump:+.1f})"
        log(f"  GN {it}: ell = {ell:.1f} (+{gain:.1f}, predicted +{pred:.1f}, ratio {rho:.2f}), max |dd| = {step_m:.3f} m, "
            f"lambda = {used:.1e}{extra}, {time.time() - t0:.0f}s")
        if gain < tol * abs(ell):
            break
    return d, beta, history
