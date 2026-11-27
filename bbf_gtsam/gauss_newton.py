r"""Ola's inner Gauss--Newton loop (`bbf.inference.gauss_newton`) with GTSAM owning the graph and the solve.

Every step builds the factor graph of the log posterior at the current point (`bbf_gtsam.posterior`),
linearises it, and solves the damped system by GTSAM's elimination. The step logic is Ola's: the
damping diagonal with its step-limit floors, :math:`\lambda` raised until the largest step is inside
`D_MAX_STEP` / `XI_MAX_STEP`, acceptance on his exact log posterior `objective.value`, :math:`\lambda`
following the ratio of the actual gain to his `predicted_gain`, the log gains :math:`u` reset to their
modes :math:`\hat u` after every step, his coarse step on every other iteration (`coarse`), and a new
ratio assignment after every accepted step (`reassign`). His step limits, `predicted_gain`,
`coarse_basis`, `coarse_step`, `cap_coarse_step` and `halve_until_ascent` are imported; the constants he writes inline are repeated here, each
with the line of his it mirrors, and have to follow his by hand.

The linear system is read back from GTSAM (`posterior.linear_system`) only for what the step logic
needs besides the solve: the diagonal of :math:`H`, the gradient, and :math:`H` for the predicted gain
and the coarse step. The coarse step's reduced system :math:`Q^\top H Q` is Ola's own solve on that
:math:`H`, permuted into his layout: a dense coupling of whole patches of seabed, not a factor graph.
The part of the exact gradient the factors' rows do not carry (`PosteriorGraph.remainder`) enters the
solve through the damping: each key's damping row :math:`\sqrt{\lambda D_k}` gets the right-hand side
:math:`\text{rem}_k / \sqrt{\lambda D_k}`, which adds :math:`\text{rem}_k` to the gradient and nothing to
the curvature, and adds no fill. Held variables (`hold_depths`) are left out of the solve as Ola
deletes their rows and columns: the moving keys are eliminated first (COLAMD with the held keys
constrained last) and the conditionals solved with the held keys at :math:`\delta = 0` (`solve_moving`).

Not ported: free sonar parameters (`Problem.psi_prior`); the ping factor has no :math:`\psi` key yet.
"""
import time
from collections.abc import Callable

import gtsam
import numpy as np
import scipy.sparse as sp
from sksparse.cholmod import CholmodNotPositiveDefiniteError

from bbf.inference import ggn
from bbf.inference.gauss_newton import (
    D_MAX_STEP,
    XI_MAX_STEP,
    cap_coarse_step,
    coarse_basis,
    coarse_step,
    halve_until_ascent,
    predicted_gain,
)
from bbf.inference.objective import Problem, data_term, value, value_and_grad
from bbf.ping.theta import psi_of

from bbf_gtsam.jacobians import Jacobians
from bbf_gtsam.keys import B, D, R
from bbf_gtsam.posterior import linear_system, posterior_graph

# Ola's inline constants, mirrored (bbf/inference/gauss_newton.py on gt-sam-main: fa29f74 plus this branch's additions); a drift from his shows
# in tests_gtsam/test_gtsam_gauss_newton.py::test_iterates_are_ola_iterates, which holds lambda to rtol 1e-12
DIAG_FLOOR = 1e-12  # line 217: floor on the damping diagonal, so a variable no factor curves is still damped
REACH_RATIO = 2.0  # line 218: a vertex the data reach has more than this times the prior's curvature
SOLVES_PER_TRY = 6  # line 248: inner loop bound, 6 * max_tries
LAM_UP_INDEFINITE = 10.0  # line 258: lambda factor after an indefinite system
LAM_MAX = 1e8  # line 266: above it the step-limit loop stops raising lambda
LAM_UP_NEAR, LAM_UP_FAR, FAR_OVER_LIMIT = 2.0, 4.0, 4.0  # line 267: lambda factor when the step is over the limits by < or >= FAR_OVER_LIMIT
LAM_UP_REJECT = 4.0  # line 283: lambda factor after a rejected step
RHO_LOW, RHO_HIGH = 0.25, 0.75  # lines 303, 305: gain ratios that raise or lower lambda
LAM_UP_POOR, LAM_DOWN, LAM_MIN = 4.0, 3.0, 1e-8  # lines 304, 306

Relin = Callable[[np.ndarray, np.ndarray, np.ndarray | None],
                 tuple[Jacobians, list[np.ndarray] | None]]  # Ola's relin(d, psi, xi) -> (J, Jb)
Reassign = Callable[[Problem, np.ndarray, list[np.ndarray], list[np.ndarray]], Problem]  # Ola's reassign(problem, d, S, fp)
History = list[dict[str, float | np.ndarray]]


def solve_moving(gfg: gtsam.GaussianFactorGraph, held: set[int], dims: dict[int, int]) -> gtsam.VectorValues:
    r"""The solution of gfg with the held keys at :math:`\delta = 0`, i.e. of the moving keys' block of the system alone."""
    if not held:
        return gfg.optimize()
    order = gtsam.Ordering.ColamdConstrainedLastGaussianFactorGraph(gfg, sorted(held))
    moving = gtsam.Ordering()
    for i in range(order.size() - len(held)):
        moving.push_back(order.at(i))
    bayes_net, _ = gfg.eliminatePartialSequential(moving)
    zero = gtsam.VectorValues()
    for k in held:
        zero.insert(k, np.zeros(dims[k]))
    return bayes_net.optimize(zero)


def _vector(delta: gtsam.VectorValues, cols: dict[int, slice]) -> np.ndarray:
    out = np.zeros(max(s.stop for s in cols.values()))
    for k, s in cols.items():
        out[s] = delta.at(k)
    return out


def _u_layout(cols: dict[int, slice], u_keys: list[int]) -> dict[str, int]:
    """Ola's `ggn.layout` entries `predicted_gain` reads: the u block is the columns u..psi, and must be contiguous."""
    starts = sorted(cols[k].start for k in u_keys)
    size = max(s.stop for s in cols.values())
    if starts != list(range(starts[0], starts[0] + len(starts))) or starts[-1] + 1 != size:
        raise RuntimeError("the u keys are not the last contiguous columns: predicted_gain would read the wrong block")
    return {"u": starts[0], "psi": size}


def _ola_order(problem: Problem, cols: dict[int, slice], u_keys: list[int]) -> np.ndarray:
    """Our column of each entry of Ola's augmented vector (`ggn.layout`: d, xi, beta, u)."""
    n = problem.mesh.n_vertices
    order = [cols[D(i)].start for i in range(n)]
    if problem.refl is not None:
        order += [cols[R(i)].start for i in range(n)]
    b = cols[B(0)]
    order += list(range(b.start, b.stop))
    order += [cols[k].start for k in u_keys]
    return np.array(order)


def _is_indefinite(err: RuntimeError) -> bool:
    """GTSAM's IndeterminantLinearSystemException reaches Python as a RuntimeError with this message."""
    return "Indeterminant linear system" in str(err)


def gauss_newton(problem: Problem,
                 d: np.ndarray,
                 beta: np.ndarray,
                 J: Jacobians,
                 xi: np.ndarray | None = None,
                 hold_depths: bool = False,
                 max_iter: int = 10,
                 tol: float = 1e-5,
                 lam: float = 1e-3,
                 max_tries: int = 10,
                 relin: Relin | None = None,
                 coarse: float | None = None,
                 reassign: Reassign | None = None,
                 log: Callable[[str], None] = print) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, History]:
    r"""Ola's `gauss_newton` on the GTSAM graph; same arguments (no free :math:`\psi`), same returns (d, :math:`\beta`, :math:`\psi`, :math:`\xi`, history)."""
    if problem.free_psi:
        raise NotImplementedError("free sonar parameters are not ported: the ping factor has no psi key")
    F, Fw = data_term(problem), data_term(problem, warm=True)  # Fw warm-starts the log-kappa modes
    n, field = problem.mesh.n_vertices, problem.refl is not None
    lay_ola = ggn.layout(problem)
    psi = np.asarray(psi_of(problem.theta), float)
    d, beta = np.asarray(d, float).copy(), np.atleast_1d(np.asarray(beta, float)).copy()
    if not field:
        xi = None
    elif xi is None:
        xi = np.zeros(n)
    else:
        xi = np.asarray(xi, float).copy()
    ell, _, det = value_and_grad(problem, d, beta, F, psi=psi, xi=xi)
    if not np.isfinite(ell):
        raise FloatingPointError(f"log posterior is {ell} at the start")
    u_start = None  # the modes Ola's last evaluation started from: none (cold) at the start
    S0 = det["S"] if field else None  # J is taken at the start: with the field its rows follow S (`ggn.assemble`)
    prior_diag = problem.prior.joint_precision().diagonal()[:n]  # Ola's: the unweighted prior, once
    P = coarse_basis(problem.mesh, coarse) if coarse is not None and not hold_depths else None
    d_keys, x_keys = [D(i) for i in range(n)], [R(i) for i in range(n)] if field else []
    history: History = [{"ell": ell, "lam": lam, "step": 0.0, "time": 0.0}]
    log(f"  GN (GTSAM) start: ell = {ell:.1f}")
    for it in range(max_iter):
        t0 = time.time()
        post = posterior_graph(problem, J, d, beta, xi, det["u"], F if u_start is None else Fw, S0, u_start)
        gfg = post.graph.linearize(post.values)
        A, b, cols = linear_system(gfg, post.values)
        lay = _u_layout(cols, post.u_keys)
        H = sp.csr_matrix(A.T @ A)
        di = np.array([cols[k].start for k in d_keys])
        xc = np.array([cols[k].start for k in x_keys], int)
        rem_d, rem_x = post.remainder(n, field)
        rem = np.zeros(A.shape[1])  # per column: the gradient the rows do not carry; the solve gets it through the damping rows
        rem[di] = rem_d
        if field:
            rem[xc] = rem_x
        g = A.T @ b + rem
        held = set(d_keys) | {B(0)} if hold_depths else set()
        dims = {k: s.stop - s.start for k, s in cols.items()}
        for k in held:
            g[cols[k]] = 0.0
        scale = np.maximum(H.diagonal(), DIAG_FLOOR)
        reach = scale[di] > REACH_RATIO * prior_diag  # vertices the data reach
        typical = np.median(scale[di][reach]) if reach.any() else 0.0
        scale[di] = np.maximum(np.maximum(scale[di], typical), np.abs(g[di]) / D_MAX_STEP)
        if field:
            scale[xc] = np.maximum(scale[xc], np.abs(g[xc]) / XI_MAX_STEP)
        accepted, new, pred, trial, kind, note = False, ell, 0.0, {}, "GN", ""
        dd, db, dx = np.zeros(n), np.zeros_like(beta), np.zeros(n)
        if P is not None and it % 2 == 0:  # Ola's coarse step: whole patches of seabed move together
            perm = _ola_order(problem, cols, post.u_keys)
            try:
                delta_ola = coarse_step(H[perm][:, perm], g[perm], P, lay_ola)
            except CholmodNotPositiveDefiniteError:
                delta_ola = None
            if delta_ola is not None:
                delta = np.zeros_like(g)
                delta[perm] = delta_ola
                delta, cap_note = cap_coarse_step(delta, di, reach)

                def trial_of(step: np.ndarray) -> tuple[float, float]:
                    return (value(problem,
                                  d + step[di],
                                  beta + step[cols[B(0)]],
                                  Fw,
                                  u0=det["u"],
                                  psi=psi,
                                  keep=trial,
                                  xi=xi,
                                  footprints=reassign is not None),
                            predicted_gain(H, g, step, lay))

                step, new, pred = halve_until_ascent(delta, ell, trial_of)
                if step is not None:
                    accepted, kind = True, "coarse"
                    dd, db = step[di], step[cols[B(0)]]
                    note = f", coarse, rms dd {float(np.sqrt(np.mean(dd**2))):.3f} m{cap_note}"  # as Ola logs it: only when taken
        used_lam = lam
        tries = 0  # rejected steps; raising lambda into the limits does not count
        for _ in range(SOLVES_PER_TRY * max_tries):
            if accepted or tries >= max_tries:
                break
            damped = gfg.clone()
            for k, s in cols.items():
                if k not in held:
                    root = np.sqrt(lam * scale[s])
                    damped.add(gtsam.JacobianFactor(k,
                                                    np.diag(root),
                                                    rem[s] / root,
                                                    gtsam.noiseModel.Unit.Create(s.stop - s.start)))
            try:
                delta = _vector(solve_moving(damped, held, dims), cols)
            except RuntimeError as err:
                if not _is_indefinite(err):
                    raise
                lam *= LAM_UP_INDEFINITE  # treat as a rejected step: more damping
                tries += 1
                continue
            big = float(np.max(np.abs(delta[di]))) / D_MAX_STEP
            if field:
                big = max(big, float(np.max(np.abs(delta[xc]))) / XI_MAX_STEP)
            if big > 1.0 and lam < LAM_MAX:  # outside the step limits: damp more, not a rejection
                lam *= LAM_UP_NEAR if big < FAR_OVER_LIMIT else LAM_UP_FAR
                continue
            dd, db = delta[di], delta[cols[B(0)]]
            if field:
                dx = delta[xc]
            pred = predicted_gain(H, g, delta, lay)
            new = value(problem,
                        d + dd,
                        beta + db,
                        Fw,
                        u0=det["u"],
                        psi=psi,
                        keep=trial,
                        xi=None if not field else xi + dx,
                        footprints=reassign is not None)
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
        if field:
            xi = xi + dx
        gain = new - ell
        rho = gain / pred if pred > 0 else np.nan
        if relin is not None:
            J, _ = relin(d, psi, xi)
        if reassign is not None:  # Ola's new ratio assignment at the accepted depths, from the trial's own render
            problem = reassign(problem, d, trial["S"], trial["fp"])
            F, Fw = F.rebind(problem), Fw.rebind(problem)
        # Ola's evaluation here warm-starts the log-gain modes from the last point's for a few Newton
        # steps; the graph's data term must start from the same modes, or on a multimodal ping-side it
        # lands on another mode and the gradient is another one (seen: 2x at one vertex)
        u_start = det["u"]
        ell, _, det = value_and_grad(problem, d, beta, Fw, u0=u_start, psi=psi, S=trial["S"], xi=xi)
        if relin is not None and field:
            S0 = det["S"]
        used = lam
        if kind == "coarse":  # the damping belongs to the full step
            lam = used_lam
        elif rho < RHO_LOW:  # the model overpromised: trust it less
            lam *= LAM_UP_POOR
        elif rho > RHO_HIGH:  # the model held: trust it more
            lam = max(lam / LAM_DOWN, LAM_MIN)
        step_m = float(np.max(np.abs(dd)))
        history.append({"ell": ell,
                        "lam": used,
                        "step": step_m,
                        "time": time.time() - t0,
                        "psi": psi.copy(),
                        "gain": gain,
                        "pred": pred,
                        "rho": rho,
                        "data": det["data"],
                        "first_return": det["first_return_value"]})
        log(f"  GN {it}: ell = {ell:.1f} (+{gain:.1f}, predicted +{pred:.1f}, ratio {rho:.2f}), "
            f"max |dd| = {step_m:.3f} m, lambda = {used:.1e}{note}, {time.time() - t0:.0f}s")
        if gain < tol * abs(ell):
            break
    return d, beta, psi, xi, history
