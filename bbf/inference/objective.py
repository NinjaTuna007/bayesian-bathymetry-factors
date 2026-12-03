r"""The log posterior of the depths and its gradient, through the rendered unit intensities.

Every data factor depends on the depths only through the unit intensities :math:`S` of the
pings (`bbf.ping.unit_intensity`): the ping factor through each ping-side's :math:`S`. So

.. math::

    \ell(d, \beta) = \log p(\beta) + \log p(d \mid \beta) + F\bigl(S(d)\bigr),

and :math:`\nabla_d F = J^\top \nabla_S F` with :math:`J = \partial S / \partial d`. The first-return
and horizon factors (`Problem.first_return`, `Problem.horizon`) depend on the geometry alone and
are added with their own gradients; the horizon factor scores the lit/dark labels. :math:`\nabla_S F`
is one JAX gradient over all pings; :math:`J^\top` is applied in chunks of pings, so memory
stays that of one chunk. The sonar parameters :math:`\psi` stay at the values in `Problem.theta`.

With `Problem.ratio` set, the passes are matched by the ratio match (`bbf.match.ratio`):
the bins of ground cells seen in several visits leave the ping factor and are scored by
:math:`\tau \sum_\text{cells} \log p(Y_{1..m})`, with :math:`\tau` = `Problem.temper` as on the ping
factor (its bins are the ping factor's otherwise, and their sums assume them independent too).
Its predicted means are the ping factor's, :math:`\bar I_b = g_c(r_b) (e^{u} S_b + N_c(r_b, o))`, with the
background law in range and transmit power :math:`o` (`bbf.ping.factor.background`), at each
ping-side's gain :math:`u` held for the round (`Problem.ratio_gain`, `ratio_gains`).

The render takes a log-reflectivity field :math:`\xi` on the vertices (`render(..., xi=)`), which a twin's
truth is rendered with (`scripts/make_twin.py`); the fit renders at :math:`\xi = 0`.
"""
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, cached_property, lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from bbf import mesh as M
from bbf.match.ratio import RatioAssignment, log_ratio_match, log_ratio_match_padded
from bbf.match.ratio import padded as pad_assignment
from bbf.ping.factor import (
    WARM_ITERS,
    laplace_ping_side,
    mode,
    predicted,
)
from bbf.ping.first_return import FirstReturn, first_return_term
from bbf.ping.horizon import Horizon, horizon_term
from bbf.ping.render import unit_intensity, unit_intensity_footprint
from bbf.ping.shadow import ping_use
from bbf.ping.theta import Theta, psi_of, render_key, render_theta
from bbf.prior import Prior


@dataclass(frozen=True, eq=False)  # hashed by identity, so the data term can be cached per problem
class Problem:
    """Everything the objective needs, with the outer loop's choices (labels) fixed.

    poses: per pass (n, 6), mesh-local; y: per pass (n, 2, B) intensities; labels: per pass
    (n, 2, n_blocks) lit/shadow labels.
    """
    mesh: M.Mesh
    prior: Prior
    theta: Theta
    poses: list[np.ndarray]
    y: list[np.ndarray]
    labels: list[np.ndarray]
    u: np.ndarray
    dr: float
    chunk: int = 32
    valid: list[np.ndarray] | None = None  # per pass (n, 2, n_blocks): blocks to use (see onset_valid)
    kappa_offset: list[np.ndarray] | None = None  # per pass (n,): known shift of the log-kappa prior mean (log power)
    first_return: FirstReturn | None = None  # first echoes per ping-side; None: no first-return factor
    horizon: Horizon | None = None  # horizon factor on the labels; None: the labels are not scored
    temper: float = 1.0  # factor on the intensity log likelihood (ping factor and ratio match): bins are not independent
    mode_grid: int = 0  # starts of each log-kappa mode search (`bbf.ping.factor.mode`); 0: from one start
    ratio: RatioAssignment | None = None  # ratio match (bbf.match.ratio); its bins leave the ping factor
    ratio_gain: list[np.ndarray] | None = None  # per pass (n, 2): the ratio match's log-kappas, held fixed (`ratio_gains`)

    @property
    def n_bins(self) -> int:
        return self.y[0].shape[-1]

    def uses(self) -> list[np.ndarray]:
        """Per pass (n, 2, B): bins the ping factor scores (those in valid lit blocks, less those of the ratio match)."""
        if self.ratio is None:
            return self._uses
        return [u & ~m for u, m in zip(self._uses, self.ratio.matched(), strict=True)]

    def uses_all(self) -> list[np.ndarray]:
        """Per pass (n, 2, B): every scored bin (valid lit blocks), whichever factor scores it."""
        return self._uses

    @cached_property
    def _uses(self) -> list[np.ndarray]:
        out = []
        for p, (y, lab) in enumerate(zip(self.y, self.labels, strict=True)):
            val = None if self.valid is None else self.valid[p]
            out.append(np.stack([ping_use(lab[t], self.n_bins, self.theta.block, None if val is None else val[t])
                                 for t in range(len(y))]))
        return out


def _chunks(n: int, size: int):
    """Index arrays of fixed length `size` covering 0..n-1; the last is padded with its final index."""
    for s in range(0, n, size):
        idx = np.arange(s, min(s + size, n))
        yield idx, np.concatenate([idx, np.full(size - len(idx), idx[-1])])


def _key(pb: Problem) -> tuple:
    """What the compiled render depends on: the mesh, theta's render fields, the samples and bins."""
    return (pb.mesh, render_key(pb.theta), np.asarray(pb.u).tobytes(), pb.n_bins, pb.dr)


def _render_chunk(key: tuple, d, poses, psi, xi):
    mesh, rkey, u_bytes, n_bins, dr = key
    th = render_theta(rkey, psi)
    u = np.frombuffer(u_bytes)
    return jnp.stack([jax.vmap(lambda pose, side=side: unit_intensity(mesh, d, pose, side, th, u, n_bins, dr, xi))(poses)
                      for side in (0, 1)], axis=1)


@cache
def _render_jit(key: tuple):
    return jax.jit(lambda d, poses, psi, xi: _render_chunk(key, d, poses, psi, xi))


def _render_footprint_chunk(key: tuple, d, poses, psi, xi):
    mesh, rkey, u_bytes, n_bins, dr = key
    th = render_theta(rkey, psi)
    u = np.frombuffer(u_bytes)
    sides = [jax.vmap(lambda pose, side=side: unit_intensity_footprint(mesh, d, pose, side, th, u, n_bins, dr, xi))(poses)
             for side in (0, 1)]
    return jnp.stack([s[0] for s in sides], axis=1), jnp.stack([s[1] for s in sides], axis=1)


@cache
def _render_footprint_jit(key: tuple):
    return jax.jit(lambda d, poses, psi, xi: _render_footprint_chunk(key, d, poses, psi, xi))


@cache
def _vjp_jit(key: tuple):
    def chunk_vjp(d, poses, psi, xi, g):
        _, vjp = jax.vjp(lambda d: _render_chunk(key, d, poses, psi, xi), d)
        return vjp(g)[0]
    return jax.jit(chunk_vjp)


@cache
def _pose_jvp_jit(key: tuple) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
    def chunk_jvp(d: jax.Array, poses: jax.Array, psi: jax.Array, xi: jax.Array) -> jax.Array:
        # each ping's S depends only on its own pose, so one tangent per component covers the chunk
        cols = []
        for k in range(poses.shape[-1]):
            t = jnp.zeros_like(poses).at[:, k].set(1.0)
            cols.append(jax.jvp(lambda x: _render_chunk(key, d, x, psi, xi), (poses,), (t,))[1])
        return jnp.stack(cols, axis=-1)
    return jax.jit(chunk_jvp)


def _psi(problem: Problem):
    return jnp.asarray(psi_of(problem.theta), dtype=float)


def _xi(problem: Problem, xi):
    r""":math:`\xi` as the render takes it: zeros when not given (the compiled render always has the argument)."""
    return jnp.zeros(problem.mesh.n_vertices) if xi is None else jnp.asarray(xi, dtype=float)


def render(problem: Problem, d, xi=None) -> list[np.ndarray]:
    r"""Unit intensities (n, 2, B) of every ping of every pass at depths d (log reflectivity :math:`\xi` default 0)."""
    pb = problem
    f = _render_jit(_key(pb))
    d, psi, xi = jnp.asarray(d), _psi(pb), _xi(pb, xi)
    out = []
    for poses in pb.poses:
        S = np.zeros((len(poses), 2, pb.n_bins))
        for idx, padded in _chunks(len(poses), pb.chunk):
            S[idx] = np.asarray(f(d, jnp.asarray(poses[padded]), psi, xi))[: len(idx)]
        out.append(S)
    return out


def render_footprints(problem: Problem, d) -> tuple[list[np.ndarray], list[np.ndarray]]:
    r"""`render` and the bins' footprints (`bbf.match.cells.footprints`) from the same samples.

    Returns (S per pass (n, 2, B), footprints per pass (n, 2, B, 2)): the ratio match takes both at a
    round's start, and one pass over the samples is half the render.
    """
    pb = problem
    f = _render_footprint_jit(_key(pb))
    d, psi, xi = jnp.asarray(d), _psi(pb), _xi(pb, None)
    S_out, q_out = [], []
    for poses in pb.poses:
        S, q = np.zeros((len(poses), 2, pb.n_bins)), np.zeros((len(poses), 2, pb.n_bins, 2))
        for idx, padded in _chunks(len(poses), pb.chunk):
            Sc, qc = f(d, jnp.asarray(poses[padded]), psi, xi)
            S[idx], q[idx] = np.asarray(Sc)[: len(idx)], np.asarray(qc)[: len(idx)]
        S_out.append(S)
        q_out.append(q)
    return S_out, q_out


def pose_jacobians(problem: Problem, d) -> list[np.ndarray]:
    r"""Per pass (n, 2, B, 6): :math:`\partial S / \partial x_t` of each ping's render in its own pose (x, y, z in m; roll, pitch, yaw in rad)."""
    pb = problem
    f = _pose_jvp_jit(_key(pb))
    d, psi, xi = jnp.asarray(d), _psi(pb), _xi(pb, None)
    out = []
    for poses in pb.poses:
        dS_dx = np.zeros((len(poses), 2, pb.n_bins, poses.shape[1]))
        for idx, padded in _chunks(len(poses), pb.chunk):
            dS_dx[idx] = np.asarray(f(d, jnp.asarray(poses[padded]), psi, xi))[: len(idx)]
        out.append(dS_dx)
    return out


RATIO_CAPACITY = 1.25  # visits and cells the compiled data term holds, relative to the first assignment it sees


class DataTerm:
    r"""A compiled data term :math:`F(S, \hat u_0)` and the arguments it takes from the problem.

    Called like a function: (value, :math:`\hat u` per pass (n, 2)). The intensities, transmit-power
    offsets, scored bins, held gains and the ratio match's cells, visits and shapes are arguments of the
    compiled function, not constants in it: the compiled core is shared by every problem with the same
    theta, temper, mode search and array shapes (`_data_core`), and `rebind` swaps in a new assignment of
    the same round without compiling again (unless it outgrows the capacity, `RATIO_CAPACITY`).
    """

    def __init__(self, core, aux, caps, warm: bool):
        self.core, self.aux, self.caps, self.warm = core, aux, caps, warm

    def __call__(self, S_list, u0_list=None):
        return self.core(S_list, u0_list, self.aux)

    def rebind(self, problem: Problem) -> "DataTerm":
        """The same compiled term with the arguments of `problem`, which differs from the one it was built for
        only in its ratio assignment and gains; a new term when the assignment exceeds the capacity."""
        a = problem.ratio
        if self.caps is None or a is None or a.n_units > self.caps[0] or a.n_cells > self.caps[1]:
            return data_term(problem, warm=self.warm)
        return DataTerm(self.core, _aux(problem, self.caps), self.caps, self.warm)


def _aux(problem: Problem, caps) -> dict:
    """The data term's arguments: intensities, offsets, scored bins (by the ping factor and in all), gains, and
    the padded cells and visits."""
    pb = problem
    out = {"y": [jnp.asarray(y) for y in pb.y],
           "offsets": ([jnp.zeros(y.shape[0]) for y in pb.y] if pb.kappa_offset is None
                       else [jnp.asarray(o, dtype=float) for o in pb.kappa_offset]),
           "uses": [jnp.asarray(u) for u in pb.uses()],
           "uses_all": [jnp.asarray(u) for u in pb.uses_all()],
           "gains": ([jnp.zeros(y.shape[:2]) for y in pb.y] if pb.ratio_gain is None
                     else [jnp.asarray(g, dtype=float) for g in pb.ratio_gain])}
    if caps is not None:
        assert pb.ratio is not None
        out["ratio"] = pad_assignment(pb.ratio, *caps)
    return out


@lru_cache(maxsize=16)
def _data_core(theta: Theta, temper: float, mode_grid: int, dr: float, matched: bool, held_gains: bool, caps, warm: bool,
               ratio: RatioAssignment | None):
    r"""The compiled :math:`F(S, \hat u_0, \text{aux})` for these constants (theta hashed by identity); `ratio` only
    without held shapes (`caps` None), when the assignment is a constant of the function."""

    def ratio_mean(th, side, y, S, off, use_all, gain):
        """Predicted means (B,) the ratio match sees for one ping-side; zeros without it."""
        if not matched:
            return jnp.zeros_like(S)
        # the ping-side's gain: held for the round when given (`ratio_gains`); otherwise its mode over
        # every scored bin, which the gradient follows (and the curvature, `ggn.assemble`, does not)
        u_r = gain if held_gains else mode(th, side, dr, y, S, use_all, offset=off, temper=temper, grid=mode_grid)[0]
        return predicted(S, u_r, th, side, dr, off)[0]

    def side_terms(th, side, y, S, use, u0, off, use_all, gain):
        if warm:
            ping, u_hat = laplace_ping_side(th, side, dr, y, S, use, u0=u0, iters=WARM_ITERS, offset=off,
                                            temper=temper, grid=mode_grid)
        else:
            ping, u_hat = laplace_ping_side(th, side, dr, y, S, use, offset=off, temper=temper, grid=mode_grid)
        return ping, u_hat, ratio_mean(th, side, y, S, off, use_all, gain)

    def F(S_list, u0_list, aux):
        th = theta
        total, u_hats, I_bars = 0.0, [], []
        ys = aux["y"]
        if u0_list is None:
            u0_list = [jnp.zeros(y.shape[:2]) for y in ys]
        for y, S, use, u0, off, ua, gn in zip(ys, S_list, aux["uses"], u0_list, aux["offsets"], aux["uses_all"],
                                              aux["gains"]):
            us, ibs = [], []
            for side in (0, 1):
                v, uh, ib = jax.vmap(lambda yy, SS, uu, u0s, oo, aa, gg, side=side:
                                     side_terms(th, side, yy, SS, uu, u0s, oo, aa, gg))(
                    y[:, side], S[:, side], use[:, side], u0[:, side], off, ua[:, side], gn[:, side])
                total = total + v.sum()
                us.append(uh)
                ibs.append(ib)
            u_hats.append(jnp.stack(us, axis=1))
            I_bars.append(jnp.stack(ibs, axis=1))
        if matched:
            lr = (log_ratio_match_padded(I_bars, aux["ratio"], caps[0], caps[0] + caps[1]) if caps is not None
                  else log_ratio_match(I_bars, ratio))
            total = total + temper * lr
        return total, u_hats

    return jax.jit(F)


@lru_cache(maxsize=8)  # one term per problem (hashed by identity); a round uses a few
def data_term(problem: Problem, warm: bool = False) -> DataTerm:
    r"""Compiled :math:`F(S, \hat u_0)` over all passes: (value, :math:`\hat u` per pass (n, 2)).

    :math:`\hat u_0` may be None (cold modes). With `warm`,
    each ping-side's log-kappa mode starts from
    :math:`\hat u_0` (per pass (n, 2), e.g. the previous evaluation's) and takes only a few
    Newton steps, which is enough within a Gauss--Newton loop where the modes move little.
    With held ratio shapes the match's arrays are padded to a capacity (`DataTerm.rebind`).
    """
    pb = problem
    matched = pb.ratio is not None and pb.ratio.n_units > 0
    caps = None
    if matched and pb.ratio.shape is not None:
        caps = (int(pb.ratio.n_units * RATIO_CAPACITY) + 16, int(pb.ratio.n_cells * RATIO_CAPACITY) + 16)
    core = _data_core(pb.theta, float(pb.temper), int(pb.mode_grid), float(pb.dr), matched, pb.ratio_gain is not None,
                      caps, warm, pb.ratio if matched and caps is None else None)
    return DataTerm(core, _aux(pb, caps), caps, warm)


@lru_cache(maxsize=16)
def _mode_jit(theta: Theta, side: int, dr: float, temper: float, mode_grid: int):
    """Compiled per-ping-side log-kappa modes of one side (`ratio_gains`), for these constants (theta by identity)."""
    return jax.jit(jax.vmap(lambda yy, SS, aa, oo: mode(theta, side, dr, yy, SS, aa, offset=oo, temper=temper,
                                                        grid=mode_grid)[0]))


def ratio_gains(problem: Problem, S) -> list[np.ndarray]:
    r"""Per pass (n, 2): each ping-side's log-kappa at its mode over all its scored bins, at the render S.

    The mode is the ping factor's (`bbf.ping.factor.mode`, with the problem's transmit-power offset,
    `temper` and `mode_grid`), over every scored bin (`Problem.uses_all`), matched or not: the gain is
    the ping-side's, whichever factor scores its bins.

    The outer loop takes these once a round and holds them fixed (`Problem.ratio_gain`), like the
    labels and the cells: the gradient then has no path through the gains, which the curvature
    (`ggn.assemble`) holds fixed too. Followed instead, a vertex that changes a few bright bins shifts
    its ping-side's gain and so every matched visit of the ping-side; on the real data that gave
    gradients of :math:`10^5` per meter with no curvature behind them.
    """
    pb = problem
    offsets = ([np.zeros(y.shape[0]) for y in pb.y] if pb.kappa_offset is None else pb.kappa_offset)
    f = [_mode_jit(pb.theta, side, float(pb.dr), float(pb.temper), int(pb.mode_grid)) for side in (0, 1)]
    out = []
    for y, Sp, ua, off in zip(pb.y, S, pb.uses_all(), offsets, strict=True):
        g = np.zeros(y.shape[:2])
        for side in (0, 1):
            g[:, side] = np.asarray(f[side](jnp.asarray(y[:, side]), jnp.asarray(Sp[:, side]), jnp.asarray(ua[:, side]),
                                            jnp.asarray(off, dtype=float)))
        out.append(g)
    return out


def ratio_gains_used(problem: Problem, S: list[np.ndarray]) -> list[np.ndarray]:
    """Per pass (n, 2): the gains the ratio match uses at the render S: the held ones (`Problem.ratio_gain`), else their modes (`ratio_gains`)."""
    if problem.ratio_gain is not None:
        return [np.asarray(g, dtype=float) for g in problem.ratio_gain]
    return ratio_gains(problem, S)


def ratio_means(problem: Problem, S, gains) -> list[np.ndarray]:
    r"""Per pass (n, 2, B): the predicted means :math:`\bar I_b` the ratio match sees, at the render S and gains (n, 2) per pass.

    As the data term's: the ping factor's mean with the background law at each ping's transmit power.
    """
    pb = problem
    th = pb.theta
    offsets = ([np.zeros(y.shape[0]) for y in pb.y] if pb.kappa_offset is None else pb.kappa_offset)
    out = []
    for Sp, g, off in zip(S, gains, offsets, strict=True):
        ib = np.stack([np.asarray(jax.vmap(lambda SS, uu, oo, side=side: predicted(SS, uu, th, side, pb.dr, oo)[0])(
            jnp.asarray(Sp[:, side]), jnp.asarray(g[:, side]), jnp.asarray(off, dtype=float))) for side in (0, 1)], axis=1)
        out.append(ib)
    return out


def data_vjp(problem: Problem, d, g_S: list[np.ndarray]) -> np.ndarray:
    r"""Gradient (n,) of :math:`\sum g_S \cdot S(d)` in d, chunked over pings."""
    pb = problem
    f = _vjp_jit(_key(pb))
    d, psi, xi = jnp.asarray(d), _psi(pb), _xi(pb, None)
    grad = np.zeros(pb.mesh.n_vertices)
    for poses, g in zip(pb.poses, g_S):
        for idx, padded in _chunks(len(poses), pb.chunk):
            gc = np.zeros((pb.chunk, 2, pb.n_bins))
            gc[: len(idx)] = g[idx]
            grad += np.asarray(f(d, jnp.asarray(poses[padded]), psi, xi, jnp.asarray(gc)))
    return grad


def _args(S, u0):
    return ([jnp.asarray(s) for s in S], None if u0 is None else [jnp.asarray(x) for x in u0])


def _first_return(problem: Problem, d):
    """(value, gradient in d, (GGN rows A, weights W)) of the first-return factor; zeros and None without it."""
    if problem.first_return is None:
        return 0.0, np.zeros(problem.mesh.n_vertices), None
    val, grad, A, W = first_return_term(problem.mesh, d, problem.poses, problem.first_return)
    return val, grad, (A, W)


def _horizon(problem: Problem, d):
    """(value, gradient in d, (GGN rows A, weights W)) of the horizon factor; zeros and None without it."""
    pb = problem
    if pb.horizon is None:
        return 0.0, np.zeros(pb.mesh.n_vertices), None
    val, grad, A, W = horizon_term(pb.mesh, d, pb.poses, pb.labels, pb.theta, pb.u, pb.dr, pb.horizon, chunk=pb.chunk)
    return val, grad, (A, W)


def _horizon_value(problem: Problem, d) -> float:
    """The horizon factor's value alone; 0 without it."""
    pb = problem
    if pb.horizon is None:
        return 0.0
    return horizon_term(pb.mesh, d, pb.poses, pb.labels, pb.theta, pb.u, pb.dr, pb.horizon, rows=False, chunk=pb.chunk)[0]


def value_and_grad(problem: Problem, d, beta, F=None, u0=None, S=None):
    r""":math:`\ell(d, \beta)`, its gradient (d, :math:`\beta`), and the data term's details.

    F: a `data_term(problem)` to reuse (it is jitted once per problem), or a warm one
    (`data_term(problem, warm=True)`) together with u0, the log-kappa modes to start from.
    details hold the rendered S, :math:`\hat u` per pass, the data term's value and its
    gradient in d (`grad_d_data`), `u_ratio`, the ratio match's gains per pass (n, 2) or None without it
    (`ggn.assemble` needs them), and `first_return` and `horizon`, those factors' GGN rows and weights
    (`ggn.assemble`) or None. S: the render at d if already done.
    """
    F = data_term(problem) if F is None else F
    S = render(problem, d) if S is None else S
    (val, u_hats), g_S = jax.value_and_grad(F, has_aux=True)(*_args(S, u0))
    grad_d = data_vjp(problem, d, [np.asarray(g) for g in g_S])
    gd_prior, gb_prior = problem.prior.grad(np.asarray(d), np.asarray(beta))
    lp_fr, g_fr, fr = _first_return(problem, d)
    lp_hz, g_hz, hz = _horizon(problem, d)
    value = float(val) + problem.prior.log_density(np.asarray(d), np.asarray(beta)) + lp_fr + lp_hz
    u_ratio = ratio_gains_used(problem, S) if problem.ratio is not None else None
    details = {"S": S, "u": [np.asarray(u) for u in u_hats], "u_ratio": u_ratio, "data": float(val), "grad_d_data": grad_d,
               "first_return": fr, "first_return_value": lp_fr, "horizon": hz, "horizon_value": lp_hz}
    return value, (grad_d + gd_prior + g_fr + g_hz, gb_prior), details


def value(problem: Problem, d, beta, F=None, u0=None, keep: dict | None = None, footprints: bool = False) -> float:
    r""":math:`\ell(d, \beta)` alone: one render and the data term, no gradient (warm with u0, as `value_and_grad`).

    keep: a dict that receives the render as "S", to pass on to `value_and_grad` at the same point, and
    with `footprints` the bins' footprints from the same render as "fp" (`render_footprints`), for a new
    ratio assignment there.
    """
    F = data_term(problem) if F is None else F
    if footprints:
        S, fp = render_footprints(problem, d)
    else:
        S, fp = render(problem, d), None
    if keep is not None:
        keep["S"] = S
        keep["fp"] = fp
    val, _ = F(*_args(S, u0))
    return (float(val) + problem.prior.log_density(np.asarray(d), np.asarray(beta))
            + _first_return(problem, d)[0] + _horizon_value(problem, d))
