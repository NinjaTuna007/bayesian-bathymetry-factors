r"""Ola's inner Gauss--Newton loop (`bbf.inference.gauss_newton`) with GTSAM owning the graph and the solve.

Every step builds the factor graph at the current point (prior with its slope factor reweighted
there, reflectivity prior, one ping factor per ping on the frozen Jacobians, first-return and
horizon factors), linearises it, and solves the damped system by GTSAM's elimination. The step
logic is Ola's: the damping diagonal with its step-limit floors, :math:`\lambda` raised until the
largest step is inside `D_MAX_STEP` / `XI_MAX_STEP`, acceptance on his exact log posterior
`objective.value`, :math:`\lambda` following the ratio of the actual gain to his `predicted_gain`,
and the log gains :math:`u` reset to their modes :math:`\hat u` after every step. His step limits
and `predicted_gain` are imported; the constants he writes inline are repeated here, each with the
line of his it mirrors, and have to follow his by hand.

The linear system is read back from GTSAM (`linear_system`) only for what the step logic needs
besides the solve: the diagonal of :math:`H`, the gradient, and :math:`H` for the predicted gain.
The part of the exact gradient the factors' rows do not carry (the ping factors' frozen J, the
first-return and horizon factors' pruned rows: `PingFactor.remainder`, `bbf_gtsam.depth_rows`), computed
when the graph is built, enters the solve through the damping: each key's damping row
:math:`\sqrt{\lambda D_k}` gets the right-hand side :math:`\text{rem}_k / \sqrt{\lambda D_k}`, which adds
:math:`\text{rem}_k` to the gradient and nothing to the curvature, and adds no fill. Held variables
(`hold_depths`) are left out of the solve as Ola deletes their rows and columns: the moving keys are
eliminated first (COLAMD with the held keys constrained last) and the conditionals solved with the
held keys at :math:`\delta = 0` (`solve_moving`). A hard constraint (`noiseModel.Constrained`) would
force GTSAM's constrained QR, which was 3e-4 off a dense solve on Ola's test problem.

Not ported: free sonar parameters (`Problem.psi_prior`); the ping factor has no :math:`\psi` key yet.
"""
import time
from collections.abc import Callable
from dataclasses import dataclass

import gtsam
import numpy as np
import scipy.sparse as sp

from bbf.inference.gauss_newton import D_MAX_STEP, XI_MAX_STEP, predicted_gain
from bbf.inference.objective import Problem, data_term, value, value_and_grad
from bbf.ping.theta import psi_of

from bbf_gtsam.first_return import first_return_graph
from bbf_gtsam.horizon import horizon_graph
from bbf_gtsam.keys import B, D, LinearizationPoint, R
from bbf_gtsam.ping import Jacobians, PingContext, PingFactor, insert_u, ping_graph
from bbf_gtsam.prior import insert_per_vertex, prior_graph, reflectivity_graph
from bbf_gtsam.depth_rows import DepthRowsFactor

# Ola's inline constants, mirrored (bbf/inference/gauss_newton.py at b9e20a4); a drift from his shows
# in tests_gtsam/test_gtsam_gauss_newton.py::test_iterates_are_ola_iterates, which holds lambda to rtol 1e-12
DIAG_FLOOR = 1e-12  # line 114: floor on the damping diagonal, so a variable no factor curves is still damped
REACH_RATIO = 2.0  # line 115: a vertex the data reach has more than this times the prior's curvature
SOLVES_PER_TRY = 6  # line 125: inner loop bound, 6 * max_tries
LAM_UP_INDEFINITE = 10.0  # line 135: lambda factor after an indefinite system
LAM_MAX = 1e8  # line 143: above it the step-limit loop stops raising lambda
LAM_UP_NEAR, LAM_UP_FAR, FAR_OVER_LIMIT = 2.0, 4.0, 4.0  # line 144: lambda factor when the step is over the limits by < or >= FAR_OVER_LIMIT
LAM_UP_REJECT = 4.0  # line 159: lambda factor after a rejected step
RHO_LOW, RHO_HIGH = 0.25, 0.75  # lines 173, 175: gain ratios that raise or lower lambda
LAM_UP_POOR, LAM_DOWN, LAM_MIN = 4.0, 3.0, 1e-8  # lines 174, 176

Relin = Callable[[np.ndarray, np.ndarray, np.ndarray | None],
                 tuple[Jacobians, list[np.ndarray] | None]]  # Ola's relin(d, psi, xi) -> (J, Jb)
History = list[dict[str, float | np.ndarray]]


@dataclass
class PosteriorGraph:
    """The factor graph at one point, its values, its u keys, and the factors whose gradient remainders the solve needs."""
    graph: gtsam.NonlinearFactorGraph
    values: gtsam.Values
    u_keys: list[int]
    depth_factors: list[DepthRowsFactor]
    ping_factors: list[PingFactor]

    def remainder(self, n: int, field: bool) -> tuple[np.ndarray, np.ndarray]:
        """Gradient in (d, xi) the factors' rows do not carry at the build point (`bbf_gtsam.depth_rows`, `PingFactor.remainder`)."""
        rem = sum((f.remainder for f in self.ping_factors), np.zeros(2 * n if field else n))
        rem[:n] += sum((f.remainder for f in self.depth_factors), np.zeros(n))
        return rem[:n], rem[n:]


def posterior_graph(problem: Problem,
                    J: Jacobians,
                    d: np.ndarray,
                    beta: np.ndarray,
                    xi: np.ndarray | None,
                    u_hat: list[np.ndarray],
                    S0: list[np.ndarray] | None = None,
                    u_start: list[np.ndarray] | None = None) -> PosteriorGraph:
    r"""All factors of the log posterior at (d, :math:`\beta`, :math:`\xi`, :math:`\hat u`), with their gradient remainders there.

    u_hat: the log-gain modes at the point (the u values); u_start: where Ola's evaluation of this point started them (`LinearizationPoint`).
    """
    point = LinearizationPoint(np.asarray(d, float), None if xi is None else np.asarray(xi, float), u_start)
    ctx = PingContext(problem, point)
    graph, ping_factors = ping_graph(ctx, J, S0)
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
    return PosteriorGraph(graph, values, ctx.u_keys(), depth_factors, ping_factors)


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
                 log: Callable[[str], None] = print) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, History]:
    r"""Ola's `gauss_newton` on the GTSAM graph; same arguments (no free :math:`\psi`), same returns (d, :math:`\beta`, :math:`\psi`, :math:`\xi`, history)."""
    if problem.free_psi:
        raise NotImplementedError("free sonar parameters are not ported: the ping factor has no psi key")
    F, Fw = data_term(problem), data_term(problem, warm=True)  # Fw warm-starts the log-kappa modes
    n, field = problem.mesh.n_vertices, problem.refl is not None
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
    d_keys, x_keys = [D(i) for i in range(n)], [R(i) for i in range(n)] if field else []
    history: History = [{"ell": ell, "lam": lam, "step": 0.0, "time": 0.0}]
    log(f"  GN (GTSAM) start: ell = {ell:.1f}")
    for it in range(max_iter):
        t0 = time.time()
        post = posterior_graph(problem, J, d, beta, xi, det["u"], S0, u_start)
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
        accepted, new, pred, trial = False, ell, 0.0, {}
        dd, db, dx = np.zeros(n), np.zeros_like(beta), np.zeros(n)
        tries = 0  # rejected steps; raising lambda into the limits does not count
        for _ in range(SOLVES_PER_TRY * max_tries):
            if tries >= max_tries:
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
                        xi=None if not field else xi + dx)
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
        # Ola's evaluation here warm-starts the log-gain modes from the last point's for a few Newton
        # steps; the graph's data term must start from the same modes, or on a multimodal ping-side it
        # lands on another mode and the gradient is another one (seen: 2x at one vertex)
        u_start = det["u"]
        ell, _, det = value_and_grad(problem, d, beta, Fw, u0=u_start, psi=psi, S=trial["S"], xi=xi)
        if relin is not None and field:
            S0 = det["S"]
        used = lam
        if rho < RHO_LOW:  # the model overpromised: trust it less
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
            f"max |dd| = {step_m:.3f} m, lambda = {used:.1e}, {time.time() - t0:.0f}s")
        if gain < tol * abs(ell):
            break
    return d, beta, psi, xi, history
