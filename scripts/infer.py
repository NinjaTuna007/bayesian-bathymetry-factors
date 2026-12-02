#!/usr/bin/env python3
r"""Bathymetry from side-scan sonar: inference on patches of the prototype's cache.

Usage: python scripts/infer.py PATCHES.npz [--patches-used A B] [--out runs/<name>.npz] [--hold-out N]
       [--levels K:ROUNDS:STEPS ...] [--temper TAU] [--free-beam] [--no-align] [--bank-start [--bank-top M]]
       [--match {field,ratio} [--cells {square,ring}] [--cell M] [--model-sd S]]

1. The later passes are moved horizontally onto the first's texture (`bbf.match.align_passes`:
   the navigation of passes minutes apart disagrees by metres, more than the reflectivity field's
   range). Mesh over the passes (h = 0.5 m, 10 m buffer); :math:`z_\mathrm{ref}` = median sonar height.
2. Start: the later first echo of each ping gives the depth under the track; the prior is a
   constant mean (the median depth under the tracks) plus an :math:`\alpha = 3` Matérn field, and
   the start depths are its conditional mean given the points. With `--bank-start`, where the
   other side echoes earlier its seabed rises to that range (`bbf.inference.init.bank_points`);
   on passes A and B of the 2026-07-10 bag that start scored 50 000 nats below the level one. (A planar trend fitted to the first echoes tilts
   with the relief under the tracks and extrapolated to depths of :math:`-2` to 40 m.)
   (Planes fitted to the intensities were tried and falsified: passes disagreed by metres, as
   the slopes absorbed errors in the gain and beam pattern.)
3. Coarse to fine in range: k = 27, then k = 9, then k = 3, each
   running the outer loop (refit of the spike parameters and the log-kappa prior,
   Gauss--Newton); Laplace standard deviations at the end. The passes are matched through a
   log-reflectivity field :math:`\xi` shared by all of them (`bbf.match.Reflectivity`), carried
   between levels. The gamma shape and the spike rates are fitted per level, after the field's
   first fit (neighbouring bins are correlated, so the means of k bins do not have the shape
   :math:`kL`), and start each level from the level before. The gain is one fixed law for both sides and the background follows the range
   and the transmit power as the water column does (`scripts/tvg_theta.py`); blocks nearer than
   `MIN_RANGE` are left out. The lit/dark labels are relative to that gain and background, so the
   scored bins do not depend on the sonar parameters :math:`\psi`. The beam is held at the 3DSS
   defaults (centre :math:`50^\circ`, width :math:`60^\circ`): free, it fitted the relief the depths had
   not yet taken up. `--free-beam` makes the beam centre and width per side unknowns of the graph
   with weak priors; the linear gain is part of the gain law and stays held. The
   transmit power enters each ping's log-kappa prior as a known offset. The first echoes, detected
   once at full resolution, enter as the first-return factor (`bbf.ping.first_return`), which ties
   the seabed under the tracks to the measured range. Every log-kappa mode is searched from a
   grid of starts and the shadow factor is differentiated through it, so the value does not
   depend on the last evaluation and the gradient is the value's.

With `--match ratio` the passes are matched by the ratio match instead (`bbf.match.ratio`): for
ground cells (`--cells`: squares of `--cell` m, or the one-ring hexagons of the mesh's faces) seen in
several visits, only the ratio of measured to predicted intensity between the visits is scored, with
the cell's reflectivity integrated out, so a reflectivity can explain only what the passes agree on; `--model-sd` is the model error on a visit's log prediction,
which caps each visit's shape. There is no field then, and :math:`\xi = 0`.

Every saved state holds the level's sonar parameters (`scripts/theta_io.py`), the moves given to
the passes and the Gauss--Newton history (gain, predicted gain and their ratio per step), for
`scripts/compare_runs.py`. `--hold-out N` leaves every N-th ping out of the fit, to score.

Uses only the intensities and the navigation; the 3DSS bathymetry is never read.
"""
import argparse
import math
import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tvg_theta as TVG
from prototype_theta import EPS, L_SHAPE
import scipy.sparse as sp
from scipy.spatial import cKDTree
from sksparse.cholmod import cho_factor
from theta_io import theta_arrays, theta_from

from bbf import prior as PR
from bbf.inference import init as I
from bbf.inference import ggn
from bbf.inference.gauss_newton import D_MAX_STEP, coarse_basis, coarse_step
from bbf.inference.loop import infer, jacobians, with_ratio
from bbf.inference.objective import _args, _first_return, _horizon, data_term, ratio_means, render, value_and_grad
from bbf.inference.multiscale import coarsen_pass, coarsen_theta
from bbf.io import Pass, load_depths, load_patch, save_depths
from bbf.match import RatioMatch, Reflectivity, align_passes
from bbf.match.ratio import log_ratio_match
from bbf.ping import Theta, psi_of, u_grid
from bbf.ping.first_return import FirstReturn
from bbf.ping.horizon import Horizon

jax.config.update("jax_enable_x64", True)

H_MESH, BUFFER = 0.5, 10.0
RHO, SIGMA, ALPHA = 5.0, 8.0, 3
SLOPE = 0.2  # prior sd of each face's depth gradient (`bbf.prior.Prior.slope`)
KAPPA_STD = 0.2  # sd of a ping-side's log gain about its side's mean: the measured ping-to-ping jitter
SIGMA_BETA = np.array([[100.0]])  # the constant mean: sd 10 m about the median first-echo depth
SIGMA_BOWL = np.diag([100.0, 100.0])  # the bowl: the same about the depth under the tracks, sd 10 m on its rise to the rim
LEVELS = [(27, 1, 6), (9, 1, 6), (3, 2, 6)]  # (bins averaged, rounds, Gauss-Newton steps)
RHO_XI, SIGMA_XI = 2.0, 1.0  # range (m) and sd of the log-reflectivity field
PSI_SD = np.array([[np.radians(10.0), np.radians(15.0), 0.5]] * 2)  # beam centre, width (rad), gain (dB/m)
FIELD_STEPS = 18  # Gauss-Newton steps of the field's first fit, at the start depths
MODE_GRID = 49  # starts of each log-kappa mode search
PSI_FREE_BEAM = np.array([[False, False, True]] * 2)  # held with --free-beam: the linear gain, part of the gain law


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_passes(path, names):
    """The passes of a file: patches of the prototype cache by name, or the passes written by legs.py (all of them)."""
    z = np.load(path)
    if "0/poses" not in z.files:
        return [load_patch(path, n) for n in names]
    n = len({k.split("/", 1)[0] for k in z.files})
    return [Pass(name=str(z[f"{i}/name"]), poses=z[f"{i}/poses"], y=z[f"{i}/y"].astype(float), dr=float(z[f"{i}/dr"]),
                 t=z[f"{i}/t"], power=z[f"{i}/power"] if f"{i}/power" in z.files else None) for i in range(n)]


def kept(ps, hold_out: int):
    """The pass without every `hold_out`-th ping (from its ping hold_out // 2); all of it for 0."""
    if hold_out <= 0:
        return ps
    keep = np.arange(ps.n_pings) % hold_out != hold_out // 2
    return dataclasses.replace(ps, poses=ps.poses[keep], y=ps.y[keep], t=ps.t[keep],
                               power=None if ps.power is None else ps.power[keep])


def gn_history(out) -> dict:
    """Per accepted Gauss--Newton step of a level (rounds concatenated): value, gain, predicted gain, ratio, time."""
    steps = [h for r in out["history"] for h in r["gn"] if "rho" in h]
    return {f"gn_{k}": np.array([h[k] for h in steps]) for k in ("ell", "gain", "pred", "rho", "step", "time", "lam")}


def objective_terms(problem, d, beta, keep_s1: bool = False) -> dict:
    r"""The terms of :math:`\ell` at depths d on a fixed problem: data (ping and match factors, also apart), first
    return, horizon, Matérn prior (with :math:`\beta`'s), slope factor."""
    total, _, det = value_and_grad(problem, d, beta)
    pr = problem.prior
    matern = dataclasses.replace(pr, slope=None, slope_nu=None).log_density(np.asarray(d), np.asarray(beta))
    out = {"total": total, "data": det["data"], "first_return": det["first_return_value"], "horizon": det["horizon_value"],
           "matern": matern, "slope": pr.log_density(np.asarray(d), np.asarray(beta)) - matern}
    out["match"] = 0.0  # the ratio match's part of data (tempered as in the data term), the rest is the ping factor's
    if problem.ratio is not None and problem.ratio.n_units > 0 and problem.ratio_gain is not None:
        Ibar = [jnp.asarray(x) for x in ratio_means(problem, det["S"], problem.ratio_gain)]
        out["match"] = float(problem.temper * log_ratio_match(Ibar, problem.ratio))
    out["ping"] = out["data"] - out["match"]
    if keep_s1 and problem.ratio is not None and problem.ratio.n_units > 0 and problem.ratio_gain is not None:
        a = problem.ratio
        unit = np.concatenate([np.asarray(u).ravel() for u in a.unit])
        I = np.concatenate([np.asarray(x, dtype=float).ravel() for x in Ibar])
        on = unit >= 0
        out["s1"] = np.bincount(unit[on], I[on], a.n_units)  # predicted sum of each visit
    return out


def match_cells(a, s1) -> np.ndarray:
    r"""Per matched cell, the ratio match's :math:`\log p(Y_{1..m})` (`log_ratio_match` split by cell) at the
    visits' predicted sums s1 (U,), with the assignment a's held shapes."""
    from scipy.special import gammaln
    k, Y, cell = np.asarray(a.shape, dtype=float), np.asarray(a.Y, dtype=float), np.asarray(a.unit_cell)
    K = np.bincount(cell, k, a.n_cells)
    z = k * Y / np.maximum(s1, 1e-300)
    return (gammaln(K) - np.bincount(cell, gammaln(k) - k * np.log(z) + np.log(Y), a.n_cells)
            - K * np.log(np.bincount(cell, z, a.n_cells)))


def step_probe(path: Path, out: dict, mesh, d, beta, passes, truth: Path, coarse=None, ratio=None,
               hold_near: float | None = None, parts_only: bool = False) -> None:
    r"""Do the solver's own steps point toward the truth? On the final problem at d (plug-ins held):

    - the damped Gauss--Newton step as `gauss_newton` takes it first (:math:`\lambda = 10^{-3}`, its diagonal
      scaling, :math:`\lambda` raised until no vertex moves more than `D_MAX_STEP`), and the undamped coarse step on
      the first grid of `coarse` (`coarse_step`, before its cap);
    - per band of distance to the tracks (seen vertices), with :math:`c = d_\mathrm{truth} - d` the true correction:
      the cosine between step and :math:`c`, and the fraction of :math:`c` the step covers,
      :math:`\langle \delta, c\rangle / \langle c, c\rangle`;
    - the objective's terms along each step direction scaled to an rms of 0.25 ... 16 m over the seen vertices,
      with the rms error to the truth by band: does going further along the solver's own direction keep gaining,
      and toward the banks?
    - with `hold_near`, two more lines with the ground within `hold_near` m of the tracks held: the coarse step and
      the straight line toward the truth (as a fraction of :math:`c`), on the outer seen ground only; the terms with the
      ratio assignment held and remade at every point (`with_ratio`, gains held), as the fit remakes it after a step.
    """
    pb = out["problem"]
    d = np.asarray(d, dtype=float)
    dt = np.asarray(load_depths(truth)[1], dtype=float)
    lay = ggn.layout(pb)
    n, ib, nb = lay["n"], lay["beta"], lay["n_beta"]
    seen = np.zeros(n, bool)
    if "scored_faces" in out:
        seen[np.asarray(mesh.triangles)[out["scored_faces"]].ravel()] = True
    v = mesh.vertices + np.asarray(mesh.origin)
    dist = cKDTree(np.concatenate([p.poses[:, :2] for p in passes])).query(v)[0]
    bands = [(lo, hi) for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50))]
    t0 = time.time()
    J = jacobians(pb, d, None)
    ell, (gd, gb), det = value_and_grad(pb, d, beta)
    H = ggn.assemble(pb, J, det["S"], det["u"], fr=det["first_return"], hz=det["horizon"], prior=pb.prior.at(d, beta),
                     u_ratio=det["u_ratio"])
    g = np.zeros(lay["size"])
    g[:n], g[ib:ib + nb] = gd, gb
    log(f"step probe: Jacobians, gradient and curvature at d in {time.time() - t0:.0f}s; ell {ell:.1f}")
    # the damped step as gauss_newton takes it first
    prior_diag = pb.prior.joint_precision().diagonal()[:n]
    scale = np.maximum(H.diagonal(), 1e-12)
    reach = scale[:n] > 2.0 * prior_diag
    typical = np.median(scale[:n][reach]) if reach.any() else 0.0
    scale[:n] = np.maximum(np.maximum(scale[:n], typical), np.abs(g[:n]) / D_MAX_STEP)
    lam = 1e-3
    while True:
        delta = cho_factor(sp.csc_matrix(H + sp.diags(lam * scale))).solve(g)
        if np.max(np.abs(delta[:n])) <= D_MAX_STEP or lam > 1e8:
            break
        lam *= 2.0
    steps = {"damped": delta[:n].copy(), "gradient": g[:n].copy()}
    if coarse is not None:
        P = coarse_basis(mesh, float(np.atleast_1d(coarse)[0]))
        steps["coarse"] = coarse_step(H, g, P, lay)[:n]
    c = dt - d
    rows = {}
    for name, st in steps.items():
        log(f"step probe {name}: rms over seen {np.sqrt(np.mean(st[seen] ** 2)):.3g}" + (f" (lambda {lam:.1e})" if name == "damped" else ""))
        log("  band     | cos(step, c) | fraction of c covered | mean step | mean c (m)")
        for lo, hi in bands + [(0, 50)]:
            m = seen & (dist >= lo) & (dist < hi)
            a, b_ = st[m], c[m]
            cos = float(a @ b_ / max(np.linalg.norm(a) * np.linalg.norm(b_), 1e-300))
            frac = float(a @ b_ / max(b_ @ b_, 1e-300))
            log(f"  {lo:2d}-{hi:2d} m  | {cos:+12.3f} | {frac:+21.4f} | {a.mean():+9.3f} | {b_.mean():+8.2f}")
            rows[(name, lo, hi)] = (cos, frac)
    # the objective along each solver direction, scaled up
    targets = (0.25, 0.5, 1, 2, 4, 8, 16)
    lines = {}
    for name in [k for k in ("damped", "coarse") if k in steps and hold_near is None]:
        st = steps[name]
        unit = st / max(np.sqrt(np.mean(st[seen] ** 2)), 1e-300)
        base = objective_terms(pb, d, beta)
        log(f"step probe line along the {name} step (terms relative to d; error rms to the truth on seen ground by band):")
        log("  rms (m) | total | data | first_return | horizon | slope | err 0-10 / 10-20 / 20-30 / 30-50 m")
        out_rows = []
        for t in targets:
            dd = d + t * unit
            terms = objective_terms(pb, dd, beta)
            errs = [np.sqrt(np.mean((dd - dt)[seen & (dist >= lo) & (dist < hi)] ** 2)) for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 50))]
            rel = {k: terms[k] - base[k] for k in terms}
            out_rows.append([t] + [rel[k] for k in ("total", "data", "first_return", "horizon", "slope")] + errs)
            log(f"  {t:7.2f} | {rel['total']:+10.0f} | {rel['data']:+10.0f} | {rel['first_return']:+9.0f} | "
                f"{rel['horizon']:+8.0f} | {rel['slope']:+8.0f} | " + " / ".join(f"{e:.2f}" for e in errs))
        lines[name] = np.array(out_rows)
    errs0 = [np.sqrt(np.mean((d - dt)[seen & (dist >= lo) & (dist < hi)] ** 2)) for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 50))]
    log("step probe: error rms at d by band 0-10 / 10-20 / 20-30 / 30-50 m: " + " / ".join(f"{e:.2f}" for e in errs0))
    if hold_near is not None:
        # the ground within hold_near m of the tracks held: along the coarse step and straight toward the truth,
        # with the ratio assignment held (as above) and remade at every point (as the fit does after a step)
        # every vertex moves (seen or not: moving the seen ones alone leaves pits that cast false shadows), with a
        # taper over hold_near -2 .. +2 m so that no step forms at the held ground's edge
        taper = np.clip((dist - hold_near + 2.0) / 4.0, 0.0, 1.0)
        dirs = {"truth, outer": taper * c}
        if "coarse" in steps and not parts_only:
            st = taper * steps["coarse"]
            dirs["coarse, outer"] = st / max(np.sqrt(np.mean(st[seen] ** 2)), 1e-300)
        times = [p.t for p in passes]
        base = objective_terms(pb, d, beta, keep_s1=True)
        s1_line = {"s1_base": base.pop("s1", None)}
        pb_d = with_ratio(pb, d, times, ratio, log=lambda *a, **k: None, gains=pb.ratio_gain) if ratio is not None else None
        base_r = objective_terms(pb_d, d, beta) if pb_d is not None else None
        log(f"step probe at d: data {base['data']:.1f} = ping {base['ping']:.1f} + match {base['match']:.1f}")
        for name, st in dirs.items():
            ts = (0.1, 0.25, 0.5, 0.75, 1.0) if name.startswith("truth") else (0.25, 0.5, 1, 2, 4)
            unit = "fraction of c" if name.startswith("truth") else "rms (m)"
            log(f"step probe line {name} (within {hold_near:.0f} m of the tracks held; {unit}; terms relative to d, "
                "held assignment | remade assignment):")
            log(f"  {unit:13s} | total held | ping held | match held | slope | horizon | total remade | ping remade | "
                "match remade | err 0-10 / 10-20 / 20-30 / 30-50 m")
            rows = []
            for t in ts:
                dd = d + t * st
                tm = objective_terms(pb, dd, beta, keep_s1=name.startswith("truth"))
                if "s1" in tm:
                    s1_line[f"s1_truth_{t:.2f}"] = tm.pop("s1")
                rel = {k: tm[k] - base[k] for k in tm}
                if pb_d is not None:
                    pb_t = with_ratio(pb, dd, times, ratio, log=lambda *a, **k: None, gains=pb.ratio_gain)
                    tr_ = objective_terms(pb_t, dd, beta)
                    rr = {k: tr_[k] - base_r[k] for k in tr_}
                else:
                    rr = {"total": np.nan, "data": np.nan, "ping": np.nan, "match": np.nan}
                errs = [np.sqrt(np.mean((dd - dt)[seen & (dist >= lo) & (dist < hi)] ** 2)) for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 50))]
                rows.append([t, rel["total"], rel["ping"], rel["match"], rel["slope"], rel["horizon"], rr["total"], rr["ping"],
                             rr["match"]] + errs)
                log(f"  {t:13.2f} | {rel['total']:+10.0f} | {rel['ping']:+9.0f} | {rel['match']:+10.0f} | {rel['slope']:+7.0f} | "
                    f"{rel['horizon']:+7.0f} | {rr['total']:+12.0f} | {rr['ping']:+11.0f} | {rr['match']:+12.0f} | "
                    + " / ".join(f"{e:.2f}" for e in errs))
            lines[name.replace(", ", "_")] = np.array(rows)
        # the ping factor taken apart at d and at the truth (outer ground), gains refitted and held at d's
        pp0 = ping_parts(pb, d)
        pp1 = ping_parts(pb, d + dirs["truth, outer"], u_held=pp0["u"])
        log(f"step probe ping parts: sum at d {pp0['value'].sum():.1f} (ping term {base['ping']:.1f}); change to the truth "
            f"{(pp1['value'] - pp0['value']).sum():+.0f} = bins {(pp1['bins'] - pp0['bins']).sum():+.0f} "
            f"[at d's gains {(pp1['bins_at_held'] - pp0['bins']).sum():+.0f}, gain refit {(pp1['bins'] - pp1['bins_at_held']).sum():+.0f}]"
            f" + gain prior {(pp1['prior'] - pp0['prior']).sum():+.0f} + Laplace {(pp1['laplace'] - pp0['laplace']).sum():+.0f}")
        f32 = lambda x: x.astype(np.float32) if x.dtype == np.float64 else x  # noqa: E731
        np.savez(path.with_name(f"{path.stem}_ping.npz"), **{f"base_{k}": f32(v_) for k, v_ in pp0.items()},
                 **{f"truth_{k}": f32(v_) for k, v_ in pp1.items()}, dr=pb.dr,
                 track=np.concatenate([np.asarray(p)[:, :2] for p in pb.poses]))
        if s1_line["s1_base"] is not None:  # per cell along the truth line: where the match term changes
            a = pb.ratio
            cells = {k.replace("s1_", "cell_"): match_cells(a, v_) for k, v_ in s1_line.items()}
            ch = cells["cell_truth_1.00"] - cells["cell_base"]
            srt = np.sort(ch)
            n1 = max(1, len(ch) // 100)
            log(f"step probe match by cell, held assignment, truth line at 1.0: {len(ch)} cells, change {ch.sum():+.0f} "
                f"(term {base['match']:.0f} at d, sum of cells {cells['cell_base'].sum():.0f}); worst 1% of cells "
                f"{srt[:n1].sum():+.0f}, worst 10 {srt[:10].sum():+.0f}, best 1% {srt[-n1:].sum():+.0f}; "
                f"cells losing {ch[ch < 0].sum():+.0f}, gaining {ch[ch > 0].sum():+.0f}")
            np.savez(path.with_name(f"{path.stem}_match.npz"), unit_cell=a.unit_cell, Y=a.Y, shape=a.shape,
                     cell_key=a.cell_key, **s1_line, **cells)
    np.savez(path.with_name(f"{path.stem}_step.npz"), **{f"line_{k}": v_ for k, v_ in lines.items()},
             **{f"step_{k}": v_ for k, v_ in steps.items()})


def ping_parts(pb, d, u_held=None, batch: int = 256) -> dict:
    r"""The ping factor at depths d taken apart, per ping-side and per bin (all passes concatenated, (P, 2[, B])).

    Per ping-side: the Laplace value (`laplace_ping_side`, as the data term with the problem's held bins),
    :math:`\hat u`, the tempered bin sum :math:`\tau \sum_b \log p(y_b \mid \hat u)`, the prior on :math:`u`
    and :math:`-\tfrac12 \log H`; with `u_held` (P, 2) also the bin sum at that u. Per bin: :math:`S_b`, its
    footprint (mean location under the weights) and the render's factors as weighted bin sums,
    :math:`S^{V=1}` (visibility one), :math:`S^{\cos=1}` (facet law one), :math:`S^\mathrm{dry}` (samples above the
    water counted), :math:`\Delta q` (footprint length per bin), the bin's log-mixture
    :math:`\log p(y_b \mid \hat u)`, its spike responsibility, :math:`\bar I_b` and whether the ping factor scores it.
    """
    from bbf.inference.objective import _psi
    from bbf.ping import geometry as G
    from bbf.ping.factor import _objective, laplace_ping_side, log_gamma, log_mixture, predicted
    from bbf.ping.render import curve_length, split_into_bins
    from bbf.ping.theta import with_psi as _wp

    th = _wp(pb.theta, _psi(pb, None))
    mesh, dr, nb, u = pb.mesh, pb.dr, pb.n_bins, jnp.asarray(pb.u)
    dj = jnp.asarray(d, dtype=float)
    offs = [np.zeros(y.shape[0]) for y in pb.y] if pb.kappa_offset is None else [np.asarray(o) for o in pb.kappa_offset]

    def render_side(pose, side):
        P, n, inside = G.samples(mesh, dj, pose, side, u)
        a, r = G.echo(th, pose, side, P, n)
        s, R = G.pose_frame(pose)
        e = (P - s) / r[:, None]
        cos2 = jnp.maximum(-jnp.sum(n * e, axis=-1), 0.0) ** 2
        V = G.horizon_visibility(P, s, u, th.shadow_margin, th.wavelength, inside)
        dq = curve_length(P[:, :2]) / dr
        wet = inside & (P[:, 2] <= th.z_water)
        facet = cos2 + th.roughness**2
        w = jnp.where(wet, a * V * dq, 0.0)
        split = lambda x: split_into_bins(r, x, nb, dr)  # noqa: E731
        S = split(w)
        out = {"S": S, "S_V1": split(jnp.where(wet, a * dq, 0.0)),
               "S_cos1": split(jnp.where(wet, a / jnp.maximum(facet, 1e-300) * V * dq, 0.0)),
               "S_dry": split(jnp.where(inside, a * V * dq, 0.0)), "dq": split(jnp.where(inside, dq, 0.0))}
        for i, k in enumerate(("qx", "qy")):
            out[k] = jnp.where(S > 0, split(w * P[:, i]) / jnp.where(S > 0, S, 1.0), jnp.nan)
        return out

    def side_stats(y, S, use, off, side, uh0):
        val, uh = laplace_ping_side(th, side, dr, y, S, use, offset=off, temper=pb.temper, grid=pb.mode_grid)
        F, ok, ys = _objective(th, side, dr, y, S, use, off, pb.temper)
        Ib, Isp = predicted(S, uh, th, side, dr, off)
        st = th.at(side)
        lp = jnp.where(ok, log_mixture(ys, Ib, Isp, th.L_ping, st.eps), 0.0)
        lsp = math.log(st.eps) + log_gamma(ys, 1.0, Isp)
        resp = jnp.where(ok, jnp.exp(lsp - log_mixture(ys, Ib, Isp, th.L_ping, st.eps)), 0.0)
        z = (uh - st.log_kappa_mean - off) / st.log_kappa_std
        prior = -0.5 * z**2 - math.log(st.log_kappa_std) - 0.5 * math.log(2 * math.pi)
        Ib0, Isp0 = predicted(S, uh0, th, side, dr, off)
        lp0 = jnp.where(ok, log_mixture(ys, Ib0, Isp0, th.L_ping, st.eps), 0.0)
        return {"value": val, "u": uh, "bins": pb.temper * lp.sum(), "prior": prior,
                "laplace": val - pb.temper * lp.sum() - prior, "bins_at_held": pb.temper * lp0.sum(),
                "lp": lp, "resp": resp, "Ibar": Ib, "used": ok}

    rf = [jax.jit(jax.vmap(lambda p, side=side: render_side(p, side))) for side in (0, 1)]
    sf = [jax.jit(jax.vmap(lambda y, S, us, o, u0, side=side: side_stats(y, S, us, o, side, u0))) for side in (0, 1)]
    parts: dict = {}
    k0 = 0
    for poses, y, use, off in zip(pb.poses, pb.y, pb.uses(), offs, strict=True):
        n = len(poses)
        for i in range(0, n, batch):
            sl = slice(i, min(i + batch, n))
            P = np.asarray(poses[sl])
            m = len(P)
            pad = np.concatenate([P, np.repeat(P[-1:], batch - m, axis=0)])
            for side in (0, 1):
                R_ = {k: np.asarray(v)[:m] for k, v in rf[side](jnp.asarray(pad)).items()}
                u0 = (np.zeros(m) if u_held is None else u_held[k0 + i:k0 + i + m, side])
                st = sf[side](jnp.asarray(y[sl, side]), jnp.asarray(R_["S"]), jnp.asarray(use[sl, side]),
                              jnp.asarray(off[sl], dtype=float), jnp.asarray(u0, dtype=float))
                for k, v in list(R_.items()) + [(k, np.asarray(v)) for k, v in st.items()]:
                    parts.setdefault(k, {}).setdefault(side, []).append(v)
            parts.setdefault("y", {}).setdefault(0, []).append(np.asarray(y[sl, 0]))
            parts["y"].setdefault(1, []).append(np.asarray(y[sl, 1]))
        k0 += n
    out = {}
    for k, v in parts.items():
        a0, a1 = np.concatenate(v[0]), np.concatenate(v[1])
        out[k] = np.stack([a0, a1], axis=1)
    if u_held is None:
        out.pop("bins_at_held")
    return out


def bin_geometry(pb, d, keys: np.ndarray) -> dict:
    r"""Per record (pass, ping, side, bin) of `keys` (m, 4): the geometry of the bin's curve samples at depths d.

    Means over the samples that fall in the bin, weighted by their echo before visibility
    (:math:`a_k \Delta q_k` times the bin's linear split): `cos_phi` (incidence, 0 = grazing/clipped) and `vis`
    (diffracted visibility V); `n_samp` the number of samples touching the bin; `r_pred` the ping side's
    predicted nearest echo range (the nearest wet, on-mesh sample with echo); `r_bin` the bin's center range.
    """
    from bbf.ping import geometry as G
    from bbf.ping.render import curve_length, split_into_bins
    th, u, dr, nb = pb.theta, jnp.asarray(pb.u), pb.dr, pb.n_bins
    dj = jnp.asarray(d)
    from bbf import mesh as Mm
    ring = jnp.asarray(Mm.ring_patches(pb.mesh))
    out = {k: np.full(len(keys), np.nan) for k in ("cos_phi", "vis", "n_samp", "r_pred", "r_last", "purity")}
    for c in (0, 1):
        def one(pose, c=c):
            P, n, inside = G.samples(pb.mesh, dj, pose, c, u)
            a, r = G.echo(th, pose, c, P, n)
            V = G.horizon_visibility(P, G.pose_frame(pose)[0], u, th.shadow_margin, th.wavelength, inside)
            wet = inside & (P[:, 2] <= th.z_water)
            e = P - G.pose_frame(pose)[0]
            e = e / jnp.linalg.norm(e, axis=-1, keepdims=True)
            cphi = jnp.maximum(-jnp.sum(n * e, -1), 0.0)
            w = jnp.where(wet, a * curve_length(P[:, :2]), 0.0)
            ws = jnp.maximum(split_into_bins(r, w, nb, dr), 1e-300)
            # cell purity: the share of the bin's echo from samples in the cell of its footprint (the bin's cell)
            q = P[:, :2]
            qb = jnp.stack([split_into_bins(r, w * q[:, i], nb, dr) for i in (0, 1)], -1) / ws[:, None]
            patch_b = ring[Mm.locate(pb.mesh, qb)[0]]
            patch_k = ring[Mm.locate(pb.mesh, q)[0]]
            x = r / dr
            i0 = jnp.floor(x).astype(jnp.int32)
            f = x - i0
            eq0 = patch_k == patch_b[jnp.clip(i0, 0, nb - 1)]
            eq1 = patch_k == patch_b[jnp.clip(i0 + 1, 0, nb - 1)]
            num = jnp.zeros(nb).at[i0].add((1 - f) * w * eq0, mode="drop").at[i0 + 1].add(f * w * eq1, mode="drop")
            return (split_into_bins(r, w * cphi, nb, dr) / ws, split_into_bins(r, w * V, nb, dr) / ws,
                    split_into_bins(r, wet.astype(float), nb, dr), jnp.min(jnp.where(wet & (a > 0), r, jnp.inf)),
                    jnp.max(jnp.where(inside, r, -jnp.inf)), num / ws)
        f = jax.jit(jax.vmap(one))
        for p_ in range(len(pb.poses)):
            m = (keys[:, 0] == p_) & (keys[:, 2] == c)
            if not m.any():
                continue
            ts = np.unique(keys[m, 1])
            pos = {t: i for i, t in enumerate(ts)}
            res = [], [], [], [], [], []
            for i in range(0, len(ts), 256):
                for acc, x in zip(res, f(jnp.asarray(np.asarray(pb.poses[p_])[ts[i:i + 256]]))):
                    acc.append(np.asarray(x))
            cp, vv, ns, rp, rl, pu = (np.concatenate(a) for a in res)
            idx = np.flatnonzero(m)
            ti = np.array([pos[t] for t in keys[idx, 1]])
            b = keys[idx, 3]
            out["cos_phi"][idx] = cp[ti, b]
            out["vis"][idx] = vv[ti, b]
            out["n_samp"][idx] = ns[ti, b]
            out["r_pred"][idx] = rp[ti]
            out["r_last"][idx] = rl[ti]
            out["purity"][idx] = pu[ti, b]
    out["r_bin"] = np.maximum(keys[:, 3], 0.5) * dr
    return out


def derivative_split(pb, d, keys: np.ndarray, verts: np.ndarray, batch: int = 32) -> np.ndarray:
    r"""(m, 4): :math:`\partial S_b / \partial d_v` of each record (pass, ping, side, bin) and vertex v, total and split
    by the path the depth takes: the samples' positions and ranges (trace, range, spreading, beam, binning), the
    facet normals (:math:`\cos^2\varphi`), the visibility V. The three parts sum to the total."""
    from bbf.ping import geometry as G
    from bbf.ping.render import curve_length, split_into_bins
    th, u, dr, nb = pb.theta, jnp.asarray(pb.u), pb.dr, pb.n_bins
    dj = jnp.asarray(d)
    sg = jax.lax.stop_gradient
    out = np.full((len(keys), 4), np.nan)

    for c in (0, 1):
        def S_b(eps, pose, v, b, ch, c=c):
            P, n, inside = G.samples(pb.mesh, dj.at[v].add(eps), pose, c, u)
            Pa = P if ch == 0 else sg(P)
            na = n if ch == 1 else sg(n)
            Pv = P if ch == 2 else sg(P)
            if ch == -1:
                Pa, na, Pv = P, n, P
            a, r = G.echo(th, pose, c, Pa, na)
            V = G.horizon_visibility(Pv, G.pose_frame(pose)[0], u, th.shadow_margin, th.wavelength, inside)
            wet = inside & (sg(P)[:, 2] <= th.z_water)
            w = jnp.where(wet, a * V * curve_length(Pa[:, :2]), 0.0) / dr
            return split_into_bins(r, w, nb, dr)[b]

        def parts(pose, v, b):
            return jnp.stack([jax.jvp(lambda e: S_b(e, pose, v, b, ch), (0.0,), (1.0,))[1] for ch in (-1, 0, 1, 2)])
        f = jax.jit(jax.vmap(parts))
        idx = np.flatnonzero(keys[:, 2] == c)
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            poses = jnp.asarray(np.stack([np.asarray(pb.poses[p_])[t] for p_, t in keys[j, :2]]))
            out[j] = np.asarray(f(poses, jnp.asarray(verts[j]), jnp.asarray(keys[j, 3])))
    return out


def fd_check(pb, d, verts, hs=(1e-3, 1e-2, 1e-1)) -> np.ndarray:
    r"""Central differences of the data term in each vertex's depth, (len(verts), len(hs)), the problem held.
    Against the gradient they show how far the linearization holds."""
    F = data_term(pb)

    def val(dd):
        return float(F(*_args(render(pb, dd), None, None))[0])
    out = np.zeros((len(verts), len(hs)))
    for i, v_ in enumerate(verts):
        for k, h in enumerate(hs):
            e = np.zeros_like(d)
            e[v_] = h
            out[i, k] = (val(d + e) - val(d - e)) / (2 * h)
    return out


def vertex_probe(path: Path, out: dict, mesh, d, passes, terms_file: Path, n_detail: int = 5, n_summary: int = 300) -> None:
    r"""The bins behind the strongest data-term gradients (final problem held).

    A bin's pull on vertex v is :math:`(\partial F / \partial S_b)\, \partial S_b / \partial d_v`, with
    :math:`\partial F / \partial S` from the compiled data term (ping factor and ratio match together) and
    :math:`\partial S / \partial d` the frozen Jacobians at d; summed over bins it is the data gradient. For the
    `n_summary` strongest vertices (from `terms_file`): where their pull comes from, by the bin's slant range
    relative to its ping side's first echo and by factor (ratio match: the bin is in a matched visit). For the
    first `n_detail`, the ten strongest bins each.
    """
    pb = out["problem"]
    d = np.asarray(d, dtype=float)
    zt = np.load(terms_file)
    top = zt["top"] if "group" in zt.files else zt["top"][:n_summary]  # a sample file lists every vertex to probe
    want = set(int(v) for v in top)
    cols = np.array(sorted(want))
    F = data_term(pb)
    S = render(pb, d)
    (_, _), (g_S,) = jax.value_and_grad(F, argnums=(0,), has_aux=True)(*_args(S, None, None))
    g_S = [np.asarray(g) for g in g_S]
    J = jacobians(pb, d, None)
    r_bins = np.maximum(np.arange(pb.n_bins), 0.5) * pb.dr  # bin centers, as bin_ranges
    r0 = pb.first_return.r0 if pb.first_return is not None else None
    matched = pb.ratio.matched() if pb.ratio is not None else None
    uses = pb.uses_all()
    vbins = cvis = None
    if pb.ratio is not None and pb.ratio.n_units:  # bins in each visit and visits in each cell
        unit_all = np.concatenate([u.ravel() for u in pb.ratio.unit])
        vbins = np.bincount(unit_all[unit_all >= 0], minlength=pb.ratio.n_units)
        cvis = np.bincount(np.asarray(pb.ratio.unit_cell), minlength=pb.ratio.n_cells)
    recs = []  # (vertex, pass, ping, side, bin, contribution, dS/dd, dF/dS, S, y, range - r0, bins in visit, visits in cell, matched, used)
    for p_, Jp in enumerate(J):
        for t, Jt in enumerate(Jp):
            for c in (0, 1):
                sub = sp.csr_matrix(Jt[c])[:, cols].tocoo()
                for b_, k_, jv in zip(sub.row, sub.col, sub.data):
                    if jv == 0:
                        continue
                    v_ = int(cols[k_])
                    if True:
                        gs = g_S[p_][t, c, b_]
                        rr = r_bins[b_] - (r0[p_][t, c] if r0 is not None else np.nan)
                        un = int(pb.ratio.unit[p_][t, c, b_]) if vbins is not None else -1
                        nvb = int(vbins[un]) if un >= 0 else 0
                        nvc = int(cvis[pb.ratio.unit_cell[un]]) if un >= 0 else 0
                        recs.append((v_, p_, t, c, b_, gs * jv, jv, gs, S[p_][t, c, b_], pb.y[p_][t, c, b_], rr, nvb, nvc,
                                     bool(matched[p_][t, c, b_]) if matched is not None else False, bool(uses[p_][t, c, b_])))
    R = np.array([r[:13] for r in recs], dtype=float)
    M_ = np.array([r[13] for r in recs]); U_ = np.array([r[14] for r in recs])
    geo = bin_geometry(pb, d, R[:, 1:5].astype(int))
    log(f"  bin geometry for {len(R)} records")
    keys = R[:, 1:5].astype(int)
    try:
        if pb.ratio_gain is not None:  # background share gN / Ibar at the held gains, and the visits' shapes
            Ib = ratio_means(pb, S, pb.ratio_gain)
            Ib0 = ratio_means(pb, [np.zeros_like(x) for x in S], pb.ratio_gain)
            geo["bg_frac"] = np.array([Ib0[p_][t, c, b_] / Ib[p_][t, c, b_] for p_, t, c, b_ in keys])
            geo["Ibar"] = np.array([Ib[p_][t, c, b_] for p_, t, c, b_ in keys])
    except Exception as exc:  # a diagnostic; the rest of the probe is still saved
        log(f"  vertex probe part failed: {exc!r}")
    try:
        if pb.ratio is not None and pb.ratio.shape is not None:
            un = np.array([pb.ratio.unit[p_][t, c, b_] for p_, t, c, b_ in keys])
            geo["k_v"] = np.where(un >= 0, np.asarray(pb.ratio.shape)[np.maximum(un, 0)], np.nan)
    except Exception as exc:  # a diagnostic; the rest of the probe is still saved
        log(f"  vertex probe part failed: {exc!r}")
    try:
        tot_v = np.bincount(R[:, 0].astype(int), np.abs(R[:, 5]))
        strong = np.abs(R[:, 5]) >= 0.01 * tot_v[R[:, 0].astype(int)]
        js = np.flatnonzero(strong)
        split = np.full((len(R), 4), np.nan)
        split[js] = derivative_split(pb, d, keys[js], R[js, 0].astype(int))
        geo["dSdd_split"] = split
        log(f"  derivative split on {len(js)} strong records; total vs Jacobian: median rel. diff "
            f"{np.nanmedian(np.abs(split[js, 0] - R[js, 6]) / np.maximum(np.abs(R[js, 6]), 1e-300)):.2e}")
    except Exception as exc:  # a diagnostic; the rest of the probe is still saved
        log(f"  vertex probe part failed: {exc!r}")
    try:
        if "group" in zt.files:
            gr = zt["group"]
            fv = list(zt["top"][gr == "top"][:4]) + list(zt["top"][gr == "random 30-50 m"][:2]) + list(zt["top"][gr == "random 2-5 m"][:0])
            fv = np.array([int(x) for x in fv])
            fd = fd_check(pb, d, fv)
            gsum = np.array([R[R[:, 0] == v_, 5].sum() for v_ in fv])
            geo["fd_verts"], geo["fd"], geo["fd_grad"] = fv, fd, gsum
            for v_, row, g_ in zip(fv, fd, gsum):
                log(f"  finite differences at vertex {v_}: h 1 mm / 1 cm / 10 cm: {row[0]:+.1f} / {row[1]:+.1f} / {row[2]:+.1f} "
                    f"(gradient {g_:+.1f})")
    except Exception as exc:  # a diagnostic; the rest of the probe is still saved
        log(f"  vertex probe part failed: {exc!r}")
    log(f"vertex probe: {len(recs)} (vertex, bin) pairs over {len(want)} vertices")
    tot = np.sum(np.abs(R[:, 5]))
    edges = [-np.inf, -1.5, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, np.inf]
    log("  share of |pull| by the bin's range from its first echo (m), and by factor:")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (R[:, 10] >= lo) & (R[:, 10] < hi)
        log(f"    [{lo:+5.1f}, {hi:+5.1f}): {np.sum(np.abs(R[m, 5])) / tot:6.1%}  (ratio match {np.sum(np.abs(R[m & M_, 5])) / tot:6.1%}, "
            f"ping factor {np.sum(np.abs(R[m & ~M_ & U_, 5])) / tot:6.1%}, not scored {np.sum(np.abs(R[m & ~U_, 5])) / tot:6.1%})")
    nan = np.isnan(R[:, 10])
    if nan.any():
        log(f"    no first echo on that ping side: {np.sum(np.abs(R[nan, 5])) / tot:6.1%}")
    for v_ in [int(x) for x in top[:n_detail]]:
        m = R[:, 0] == v_
        sel = np.flatnonzero(m)[np.argsort(-np.abs(R[m, 5]))][:10]
        log(f"  vertex {v_}: {m.sum()} bins, pull sum {R[m, 5].sum():+.1f}; strongest:")
        for i in sel:
            _, p_, t, c, b_, con, jv, gs, Sb, yb, rr = R[i][:11]
            log(f"    pass {int(p_)} ping {int(t)} {'port' if c == 0 else 'stbd'} bin {int(b_)} (r - r0 {rr:+.2f} m): pull {con:+.1f} = "
                f"dF/dS {gs:+.3g} x dS/dd {jv:+.3g}; S {Sb:.3g}, y {yb:.3g}, {'ratio' if M_[i] else ('ping' if U_[i] else 'unscored')}")
    np.savez(path.with_name(f"{path.stem}_vertex.npz"), rec=R, matched=M_, used=U_, **geo,
             **({"group": zt["group"], "top_list": zt["top"]} if "group" in zt.files else {}))


def term_probe(path: Path, out: dict, mesh, d, beta, passes, truth: Path, top: int = 300) -> None:
    r"""Which terms make the gradient at d, and which vertices carry it (final problem held).

    Per band of distance to the tracks (seen vertices): each term's share of the gradient energy and its pull
    toward the truth :math:`g_k \cdot (d_\mathrm{truth} - d)`. For the `top` vertices by :math:`|g|`: their dominant
    term, distance, depth error, and the number and weight of first-return and horizon GGN rows touching them.
    """
    pb = out["problem"]
    d = np.asarray(d, dtype=float)
    dt = np.asarray(load_depths(truth)[1], dtype=float)
    n = mesh.n_vertices
    _, (gd, _), det = value_and_grad(pb, d, beta)
    _, g_fr, fr = _first_return(pb, d)
    _, g_hz, hz = _horizon(pb, d)
    g_mat = np.asarray(dataclasses.replace(pb.prior, slope=None, slope_nu=None).grad(d, beta)[0])  # ascent direction
    g_prior = np.asarray(pb.prior.grad(d, beta)[0])
    terms = {"data": np.asarray(det["grad_d_data"]), "first_return": np.asarray(g_fr), "horizon": np.asarray(g_hz),
             "matern": g_mat, "slope": g_prior - g_mat}
    total = sum(terms.values())
    log(f"term probe: |sum of terms - gradient| max {np.max(np.abs(total - gd)):.3g} (gradient rms {np.sqrt(np.mean(gd**2)):.3g})")
    seen = np.zeros(n, bool)
    if "scored_faces" in out:
        seen[np.asarray(mesh.triangles)[out["scored_faces"]].ravel()] = True
    v = mesh.vertices + np.asarray(mesh.origin)
    dist = cKDTree(np.concatenate([p.poses[:, :2] for p in passes])).query(v)[0]
    c = dt - d

    def row_stats(rows):  # per vertex: rows touching it and their summed weight W * a^2
        cnt, wsum = np.zeros(n), np.zeros(n)
        if rows is None:
            return cnt, wsum
        A, W = rows
        A = sp.csr_matrix(A)
        Wv = np.asarray(W).ravel()
        cnt = np.asarray((A != 0).sum(axis=0)).ravel()[:n]
        wsum = np.asarray(A.multiply(A).T @ Wv).ravel()[:n]
        return cnt, wsum

    fr_cnt, fr_w = row_stats(fr)
    hz_cnt, hz_w = row_stats(hz)
    names = list(terms)
    log("term probe by band: share of the gradient energy per term | pull toward the truth g_k . c per term")
    log("  band     | " + " ".join(f"{k:>12s}" for k in names) + " || " + " ".join(f"{k:>12s}" for k in names))
    for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50)):
        m = seen & (dist >= lo) & (dist < hi)
        tot = np.sum(gd[m] ** 2)
        log(f"  {lo:2d}-{hi:2d} m  | " + " ".join(f"{np.sum(terms[k][m] ** 2) / tot:12.1%}" for k in names) + " || "
            + " ".join(f"{terms[k][m] @ c[m]:+12.3g}" for k in names))
    idx = np.flatnonzero(seen)
    idx = idx[np.argsort(-np.abs(gd[idx]))][:top]
    dom = np.array([names[int(np.argmax([abs(terms[k][i]) for k in names]))] for i in idx])
    log(f"term probe: the top {top} vertices by |g| (seen): dominant term counts "
        + ", ".join(f"{k} {int(np.sum(dom == k))}" for k in names))
    log(f"  distance to track: median {np.median(dist[idx]):.1f} m, 90% under {np.percentile(dist[idx], 90):.1f} m; "
        f"|g| median {np.median(np.abs(gd[idx])):.0f}; depth error median {np.median(np.abs(c[idx])):.2f} m")
    log(f"  first-return rows touching them: median {np.median(fr_cnt[idx]):.0f} (all seen vertices within 2 m of a track: "
        f"{np.median(fr_cnt[seen & (dist < 2)]):.0f}); weight median {np.median(fr_w[idx]):.3g} vs {np.median(fr_w[seen & (dist < 2)]):.3g}")
    log(f"  horizon rows touching them: median {np.median(hz_cnt[idx]):.0f} (all seen: {np.median(hz_cnt[seen]):.0f}); "
        f"weight median {np.median(hz_w[idx]):.3g} vs {np.median(hz_w[seen]):.3g}")
    for i in idx[:15]:
        log(f"  vertex {i}: dist {dist[i]:5.1f} m, d {d[i]:6.2f} truth {dt[i]:6.2f}, g {gd[i]:+9.1f} = "
            + " ".join(f"{k} {terms[k][i]:+.1f}" for k in names) + f"; fr rows {fr_cnt[i]:.0f} w {fr_w[i]:.3g}, hz rows {hz_cnt[i]:.0f}")
    np.savez(path.with_name(f"{path.stem}_terms.npz"), top=idx, dominant=dom, fr_cnt=fr_cnt, fr_w=fr_w, hz_cnt=hz_cnt,
             hz_w=hz_w, **{f"g_{k}": v_ for k, v_ in terms.items()})


def probe(path: Path, out: dict, mesh, d, passes, eps: float = 0.05) -> None:
    r"""Fisher information about lifting groups of vertices, from each data source, on the final problem held.

    For a direction :math:`\delta` (minus one on a group of seen vertices: the seabed rises by one meter there),
    the predicted means are rendered at :math:`d \pm \epsilon\delta` (labels, cells, visits, held log-kappas
    and shapes of the final problem) and :math:`s = \partial \log \bar I / \partial \epsilon` taken by central
    difference, per bin and per visit (:math:`\bar I_v` the sum over its bins). Information along
    :math:`\delta`:

    - ratio match: :math:`\sum_\text{cells} \sum_v k_v (s_v - \bar s_c)^2` with :math:`\bar s_c` the
      :math:`k`-weighted mean of the cell, the Fisher information of :math:`\log p(Y_v)` with the cell's
      reflectivity integrated out (`log_ratio_match`);
    - the same visits with the cell reflectivity known: :math:`\sum_v k_v s_v^2` (what the ratio gives up);
    - ping factor (scored bins outside matched cells): :math:`L \sum_b (s_b - \bar s)^2` per ping side, its
      reflectivity integrated out (:math:`\bar s` the side's mean), spikes ignored.

    The square root of the inverse is the standard deviation of a uniform lift of the group that each source
    alone would allow. Groups: seen vertices by distance to the nearest track, and seen vertices whose current
    depth is under 6 m (the rim, when the run starts at a twin's truth).
    """
    pb = out["problem"]
    ra = pb.ratio
    seen = np.zeros(mesh.n_vertices, bool)
    if "scored_faces" in out:
        seen[np.asarray(mesh.triangles)[out["scored_faces"]].ravel()] = True
    v = mesh.vertices + np.asarray(mesh.origin)
    dist = cKDTree(np.concatenate([p.poses[:, :2] for p in passes])).query(v)[0]
    groups = {f"{lo}-{hi} m": seen & (dist >= lo) & (dist < hi) for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50))}
    groups["depth < 6 m"] = seen & (np.asarray(d) < 6.0)
    gains = pb.ratio_gain
    L = float(pb.theta.L)
    uses = pb.uses_all()
    matched = ra.matched() if ra is not None else [np.zeros(u.shape, bool) for u in uses]

    def log_means(dd):
        S = render(pb, dd)
        g = gains if gains is not None else [np.zeros(u.shape[:2]) for u in uses]
        return [np.log(np.maximum(m, 1e-300)) for m in ratio_means(pb, S, g)], [np.asarray(m) for m in ratio_means(pb, S, g)]

    rows, res = [], {}
    for name, grp in groups.items():
        t0 = time.time()
        delta = -grp.astype(float)
        lp, mp = log_means(np.asarray(d) + eps * delta)
        lm, mm = log_means(np.asarray(d) - eps * delta)
        sb = [(a - b) / (2 * eps) for a, b in zip(lp, lm)]  # per bin
        info_ratio = info_known = 0.0
        if ra is not None and ra.n_units:
            unit = np.concatenate([u.ravel() for u in ra.unit])
            on = unit >= 0
            Ip = np.bincount(unit[on], np.concatenate([m.ravel() for m in mp])[on], minlength=ra.n_units)
            Im = np.bincount(unit[on], np.concatenate([m.ravel() for m in mm])[on], minlength=ra.n_units)
            sv = (np.log(Ip) - np.log(Im)) / (2 * eps)
            k = np.asarray(ra.shape) if ra.shape is not None else np.full(ra.n_units, L)
            cell = np.asarray(ra.unit_cell)
            K = np.bincount(cell, k, minlength=ra.n_cells)
            sbar = np.bincount(cell, k * sv, minlength=ra.n_cells) / np.maximum(K, 1e-300)
            info_ratio = float(np.sum(k * (sv - sbar[cell]) ** 2))
            info_known = float(np.sum(k * sv**2))
        info_ping = 0.0
        for s_, u_, m_ in zip(sb, uses, matched):
            w = np.asarray(u_, bool) & ~np.asarray(m_, bool)
            for c in (0, 1):
                ws, ss = w[:, c], np.where(w[:, c], s_[:, c], 0.0)
                n = ws.sum(1)
                mean = ss.sum(1) / np.maximum(n, 1)
                info_ping += L * float(np.sum(np.where(ws, (s_[:, c] - mean[:, None]) ** 2, 0.0)))
        res[name] = (int(grp.sum()), info_ratio, info_known, info_ping)
        log(f"probe {name}: {grp.sum()} vertices; information ratio match {info_ratio:.3g}, same visits with known "
            f"reflectivity {info_known:.3g}, ping factor {info_ping:.3g} ({time.time() - t0:.0f}s)")
    log("probe summary: sd (m) of a uniform lift of the group allowed by each source alone")
    log("  group        | vertices | ratio match | known reflectivity | ping factor")
    for name, (n, a, b, c) in res.items():
        sd = [1 / np.sqrt(x) if x > 0 else np.inf for x in (a, b, c)]
        log(f"  {name:12s} | {n:8d} | {sd[0]:11.3g} | {sd[1]:18.3g} | {sd[2]:11.3g}")
    np.savez(path.with_name(f"{path.stem}_probe.npz"), names=np.array(list(res)), values=np.array(list(res.values())))


def band_weight(mesh, passes, lo: float, hi: float, ramp: float = 2.0) -> np.ndarray:
    """(n,) weight of each vertex for the band [lo, hi) m from the nearest track, ramped linearly over `ramp` m inside each edge."""
    v = mesh.vertices + np.asarray(mesh.origin)
    dist = cKDTree(np.concatenate([p.poses[:, :2] for p in passes])).query(v)[0]
    up = np.ones_like(dist) if lo <= 0 else np.clip((dist - lo) / ramp, 0.0, 1.0)
    return up * np.clip((hi - dist) / ramp, 0.0, 1.0)


def sweep(path: Path, out: dict, mesh, d, beta, alphas, froms, bands=None, passes=None) -> None:
    r"""Evaluate the terms of :math:`\ell` along :math:`d_0 + \alpha (d - d_0)` for each :math:`d_0`, on the final
    problem (labels, cells, gains and theta of the run held); write `<stem>_sweep.npz` and print the terms
    relative to :math:`\alpha = 1`. With `bands` ((lo, hi) m from the tracks), the line moves only the band:
    :math:`d - w\,(1 - \alpha)(d - d_0)`, :math:`w` the band's weight with ramped edges (`band_weight`), so the
    rest stays at the run's depths; one profile per band and :math:`d_0`."""
    problem = out["problem"]
    seen = np.zeros(mesh.n_vertices, bool)
    if "scored_faces" in out:
        seen[np.asarray(mesh.triangles)[out["scored_faces"]].ravel()] = True
    else:
        seen[:] = True
    res = {}
    weights = [("all", None)] if not bands else [(f"{lo:g}-{hi:g} m", band_weight(mesh, passes, lo, hi)) for lo, hi in bands]
    for src, (bname, w) in [(s_, b_) for s_ in froms for b_ in weights]:
        d0 = np.full_like(d, d[seen].mean()) if src == "mean" else np.asarray(load_depths(Path(src))[1], dtype=float)
        name = ("mean" if src == "mean" else Path(src).stem) + ("" if w is None else f", band {bname}")
        rows = []
        for a in alphas:
            t0 = time.time()
            da = d0 + a * (d - d0) if w is None else d - w * (1 - a) * (d - d0)
            rows.append(objective_terms(problem, da, beta))
            log(f"sweep {name} alpha {a:.2f}: " + ", ".join(f"{k} {v:.1f}" for k, v in rows[-1].items())
                + f" ({time.time() - t0:.0f}s)")
        keys = list(rows[0])
        res[name] = np.array([[r[k] for k in keys] for r in rows])
        ref = res[name][list(alphas).index(1.0)] if 1.0 in alphas else res[name][-1]
        log(f"sweep {name}, relative to alpha 1 (positive: better than d):")
        log("  alpha | " + " | ".join(f"{k:>12s}" for k in keys))
        for a, row in zip(alphas, res[name]):
            log(f"  {a:5.2f} | " + " | ".join(f"{v:12.1f}" for v in row - ref))
    np.savez(path.with_name(f"{path.stem}_sweep.npz"), alphas=np.asarray(alphas), terms=np.array(keys),
             **{f"from_{k.replace(' ', '_').replace(',', '')}": v for k, v in res.items()})
    log(f"wrote {path.with_name(f'{path.stem}_sweep.npz')}")


def save_precision(path: Path, out: dict, mesh) -> None:
    r"""Write the Laplace precision :math:`H` and its free rows to `<stem>_H.npz`, and to `<stem>_seen.npz` the
    number of scored faces at each vertex (`count`, the seen mask of `scripts/twin_eval.py`)."""
    H = out["precision"].tocsr()
    np.savez(path.with_name(f"{path.stem}_H.npz"), data=H.data, indices=H.indices, indptr=H.indptr,
             shape=H.shape, free=out["precision_free"], n=mesh.n_vertices)
    if "scored_faces" in out:
        tri = np.asarray(mesh.triangles)[out["scored_faces"]]
        np.savez(path.with_name(f"{path.stem}_seen.npz"), count=np.bincount(tri.ravel(), minlength=mesh.n_vertices))


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("patches", type=Path)
    ap.add_argument("--patches-used", nargs="+", default=["A", "B"], dest="names")
    ap.add_argument("--out", type=Path, default=Path("runs/inference.npz"))
    ap.add_argument("--hold-out", type=int, default=0, help="leave every N-th ping out of the fit (0: none)")
    ap.add_argument("--levels", nargs="+", default=None, metavar="K:ROUNDS:STEPS",
                    help="bins averaged, rounds and Gauss-Newton steps per level (default 27:1:6 9:1:6 3:2:6)")
    ap.add_argument("--temper", type=float, nargs="+", default=[1.0], metavar="TAU",
                    help="factor on the intensity log likelihood; several: one per round (continuation), the last repeated")
    ap.add_argument("--init", type=Path, default=None, metavar="STATE",
                    help="continue from a saved state of the same data and mesh: its depths, trend and parameters")
    ap.add_argument("--start-from", type=Path, default=None, metavar="STATE",
                    help="start at a saved state's depths on the same mesh (e.g. a twin's truth); the trend, the "
                         "parameters and the levels stay this run's own")
    ap.add_argument("--bank-start", action="store_true",
                    help="raise a bank in the start where a ping's other side echoes earlier (default: the later echo alone)")
    ap.add_argument("--bank-top", type=float, default=None, metavar="M",
                    help="continue each bank of the start up to M metres below the sonar (default: to where it touches the first echo)")
    ap.add_argument("--free-beam", action="store_true", help="fit the beam centre and width per side (default: held)")
    ap.add_argument("--no-align", action="store_true", help="leave the later passes where the navigation has them")
    ap.add_argument("--h", type=float, default=H_MESH, help="mesh spacing (m)")
    ap.add_argument("--alpha", type=int, default=ALPHA, choices=(2, 3), help="SPDE order of the depth prior")
    ap.add_argument("--slope", type=float, default=SLOPE, help="prior sd of each face's depth gradient; 0: no slope factor")
    ap.add_argument("--slope-nu", type=float, help="degrees of freedom of a Student-t slope factor (heavy tails: banks); "
                                                    "default: Gaussian")
    ap.add_argument("--kappa-std", type=float, default=KAPPA_STD, help="sd of a ping-side's log gain about its side's mean; 0: fitted")
    ap.add_argument("--sigma-xi", type=float, default=SIGMA_XI, help="prior sd of the log-reflectivity field")
    ap.add_argument("--beam-response", type=Path, metavar="FILE.npz",
                    help="each side's measured correction to the Gaussian beam in beam angle (scripts/beam_response.py), held")
    ap.add_argument("--match", choices=("field", "ratio"), default="field",
                    help="how the passes are matched: a shared log-reflectivity field, or the ratio of measured to "
                         "predicted intensity on shared ground cells (bbf.match.ratio)")
    ap.add_argument("--visits-every-step", action="store_true", dest="per_step",
                    help="ratio match: reassign cells and visits after every accepted step, not once a round")
    ap.add_argument("--cells", choices=("square", "ring"), default="square",
                    help="ratio match: square ground cells of side --cell, or the one-ring hexagons of the mesh faces")
    ap.add_argument("--cell", type=float, default=1.0, help="ratio match: side of a square ground cell (m)")
    ap.add_argument("--model-sd", type=float, default=0.0,
                    help="ratio match: sd of the model error on a visit's log prediction (0: speckle alone)")
    ap.add_argument("--no-field", action="store_true",
                    help="no log-reflectivity field: each ping-side keeps one reflectivity (its gain), the passes are not matched")
    ap.add_argument("--sweep", type=float, nargs="+", metavar="ALPHA",
                    help="after the run, evaluate the objective's terms at d0 + alpha (d - d0) on the final problem "
                         "(labels, cells and theta held), d the run's depths, for each d0 of --sweep-from")
    ap.add_argument("--sweep-from", nargs="+", default=["mean"], metavar="STATE",
                    help="d0 of --sweep: saved states, or 'mean' (the depths' mean over the seen vertices: scaling the relief)")
    ap.add_argument("--kappa-from", type=Path, metavar="TWIN.npz",
                    help="the ratio match holds these per-ping-side log reflectivities (<pass>/log_kappa of a twin "
                         "written by make_twin.py) instead of their modes at each render")
    ap.add_argument("--freeze-plugins", action="store_true",
                    help="set every plug-in (theta, cells and visits, reflectivities, shapes, slope faces) in round 0 "
                         "and keep them; no reassignment after steps")
    ap.add_argument("--plugins-at", type=Path, metavar="STATE",
                    help="round 0 sets its plug-ins at these depths (a saved state), not at the start; with "
                         "--freeze-plugins, e.g. a twin's truth while the depths start flat")
    ap.add_argument("--sweep-bands", nargs="+", metavar="LO:HI",
                    help="with --sweep, move only the vertices LO-HI m from the tracks (edges ramped over 2 m), one profile each")
    ap.add_argument("--step-probe", type=Path, metavar="TRUTH",
                    help="after the run, the first damped and coarse Gauss-Newton steps on the final problem, projected on "
                         "TRUTH - d per band, and the objective along each step direction scaled up; <out>_step.npz")
    ap.add_argument("--step-probe-hold-near", type=float, default=None, metavar="M",
                    help="with --step-probe, also the lines with the ground within M m of the tracks held, toward the "
                         "truth and along the coarse step, with the ratio assignment held and remade")
    ap.add_argument("--step-probe-parts-only", action="store_true",
                    help="with --step-probe-hold-near, only the line toward the truth (not along the coarse step)")
    ap.add_argument("--term-probe", type=Path, metavar="TRUTH",
                    help="after the run, the gradient at d split by term (data, first return, horizon, Matern, slope) and "
                         "by band, and the strongest vertices with their dominant term; <out>_terms.npz")
    ap.add_argument("--vertex-probe", type=Path, metavar="TERMS.npz",
                    help="after the run, the bins behind the strongest gradient vertices (the `top` list of a --term-probe "
                         "output): each bin's pull dF/dS * dS/dd on the vertex, its range from the first echo, and its factor")
    ap.add_argument("--probe", action="store_true",
                    help="after the run, the Fisher information the ratio match and the ping factor carry about lifting "
                         "the seabed by distance band (and its shallow rim), on the final problem; <out>_probe.npz")
    ap.add_argument("--shared-gain", action="store_true",
                    help="one gain per ping-side: the ping factor scores its bins at the ratio match's gain (mode over all the side's bins) instead of its own")
    ap.add_argument("--slope-coarse", type=float, default=None, metavar="M",
                    help="the Student-t slope factor measures gradients from a surface on an M m grid fitted to the depths each round: roughness below M m is penalized, the coarse relief (banks) is left to the Matern prior")
    ap.add_argument("--ping-model-sd", type=float, default=0.0, metavar="S",
                    help="log-normal model error on each bin's prediction in the ping factor: shape L / (1 + L S^2), as --model-sd for the match")
    ap.add_argument("--roughness", type=float, default=0.0, metavar="S",
                    help="facet law cos^2(phi) + S^2 in place of cos^2(phi) (0: pure Lambert)")
    ap.add_argument("--min-visit-bins", type=int, default=1,
                    help="ratio match: bins a visit needs; smaller visits stay in the ping factor")
    ap.add_argument("--onset-predicted", type=float, default=None, metavar="M",
                    help="also leave out, each round, the blocks from the measured first echo to M m past the later of "
                         "it and the first echo predicted at that round's depths")
    ap.add_argument("--onset-after", type=float, default=0.0, metavar="M",
                    help="also leave out of both intensity factors the bins within M m past each ping side's first echo")
    ap.add_argument("--save-precision", action="store_true",
                    help="also write the Laplace precision (<out>_H.npz) and the seen vertices (<out>_seen.npz)")
    ap.add_argument("--slope-everywhere", action="store_true",
                    help="apply the slope factor on every face (default: only on faces under a scored bin, "
                         "so that unseen seabed is left to the Matern field and stays uncertain)")
    ap.add_argument("--coarse", type=float, nargs="+", default=None, metavar="M",
                    help="alternate the damped step with an undamped step on a depth grid of this spacing (m): moves large scales; several: taken in turn")
    ap.add_argument("--xi-from", type=Path, metavar="STATE.npz",
                    help="start the reflectivity at this saved state's field and take it as the prior mean "
                         "(with a small --sigma-xi: the field held, e.g. at a synthetic truth)")
    ap.add_argument("--rho-xi", type=float, default=RHO_XI, help="range of the log-reflectivity field (m)")
    ap.add_argument("--hold-shape", type=float, metavar="L",
                    help="gamma shape of the bins at every level, held instead of fitted")
    ap.add_argument("--hold-eps", type=float, nargs=2, metavar=("PORT", "STBD"),
                    help="spike rate of a level's bins per side, held (with --hold-shape); default: the prototype's per bin, coarsened")
    ap.add_argument("--trend", choices=("constant", "bowl"), default="constant",
                    help="mean depth: one constant, or a bowl across the track (bbf.prior.bowl_design) whose rise to the rim is fitted")
    ap.add_argument("--bowl-scale", type=float, default=None, metavar="M",
                    help="distance from the nearest track at which the bowl reaches its rim "
                         "(default: the far edges' median distance with --far-edge, else 30)")
    ap.add_argument("--far-edge", action="store_true",
                    help="label everything beyond each ping-side's far edge (where the seabed ends for good) dark, "
                         "and start with the seabed at the water surface there; "
                         "with --horizon, score it up to --far-extent m beyond")
    ap.add_argument("--no-far-start", action="store_true",
                    help="with --far-edge, keep the far-edge points out of the start (labels and horizon scoring only)")
    ap.add_argument("--far-rise", type=float, default=0.0, metavar="M",
                    help="height of the water surface above the sonar, for the far-edge points of the start (default 0)")
    ap.add_argument("--far-extent", type=float, default=10.0, metavar="M",
                    help="metres beyond the far edge whose dark blocks the horizon factor scores (default 10)")
    ap.add_argument("--horizon", action="store_true",
                    help="score the lit/dark labels by the horizon factor (line of sight to the seabed) instead of the dark-block term")
    ap.add_argument("--cpu", action="store_true", help="run JAX on the CPU (default: the GPU when there is one)")
    args = ap.parse_args()
    if args.cpu:
        jax.config.update("jax_platforms", "cpu")
    chunk = 32 if jax.default_backend() == "cpu" else 256
    log(f"JAX on {jax.default_backend()}, {chunk} pings per batch")
    t_start = time.time()

    levels = LEVELS if args.levels is None else [tuple(int(v) for v in lv.split(":")) for lv in args.levels]
    passes = [kept(p, args.hold_out) for p in load_passes(args.patches, args.names)]
    raw, moves = list(passes), np.zeros((len(passes), 2))
    theta = Theta(noise=TVG.NOISE, L=L_SHAPE, eps=EPS, eta=10 * TVG.NOISE, zeta=100 * TVG.NOISE, ell=2.0,
                  log_kappa_mean=TVG.LOG_KAPPA_MEAN, log_kappa_std=2.0, gain_db=TVG.GAIN_DB,
                  noise_slope=TVG.NOISE_SLOPE, noise_power=TVG.NOISE_POWER)
    if args.beam_response is not None:
        br = np.load(args.beam_response)
        theta = dataclasses.replace(theta, beam_knots=br["beam_knots"], beam_log=br["beam_log"])
        log(f"beam response from {args.beam_response}: {len(br['beam_knots'])} knots, range {np.ptp(br['beam_log'], axis=1).round(2)} log units")
    if args.ping_model_sd:
        theta = dataclasses.replace(theta, model_sd=args.ping_model_sd)
        log(f"ping factor: model error sd {args.ping_model_sd}, shape L / (1 + L s^2)")
    if args.roughness:
        theta = dataclasses.replace(theta, roughness=args.roughness)
        log(f"facet law cos^2 + {args.roughness}^2")
    # first echoes, and with them the horizontal offset of each later pass against the first
    r0 = [I.first_echo(p, theta) for p in passes]
    z_seabed = float(np.median(np.concatenate([I.first_echo_points(p, r) for p, r in zip(passes, r0)])[:, 2]))
    if not args.no_align:
        passes, found = align_passes(passes, r0, z_seabed)
        for p, off in zip(passes[1:], found[1:]):
            if off is None:
                log(f"pass {p.name}: too little shared ground with {passes[0].name} for an offset")
            else:
                log(f"pass {p.name}: texture peak {off.corr:+.2f} ({off.z:.1f} sd; {off.corr_zero:+.2f} unmoved) at "
                    f"({off.move[0]:+.2f}, {off.move[1]:+.2f}) m east, north: {'moved' if off.z >= 5.0 else 'left'}")
        moves = np.array([p.poses[0, :2] - q.poses[0, :2] for p, q in zip(passes, raw)])
    mesh = I.mesh_for_passes(passes, h=args.h, buffer=BUFFER)
    log(f"{sum(p.n_pings for p in passes)} pings in {len(passes)} passes; mesh {mesh.n_vertices} vertices, "
        f"z_ref {mesh.z_ref:.2f}")

    design = None  # set below for the bowl trend, once the points off the tracks are known

    def prior_of(beta):
        return PR.Prior(mesh, RHO, SIGMA, mu_beta=beta, Sigma_beta=SIGMA_BETA if design is None else SIGMA_BOWL, alpha=args.alpha,
                        slope=args.slope or None, slope_nu=args.slope_nu, design=design)

    # start: first echoes under the tracks, the GMRF conditional mean elsewhere
    pts = np.concatenate([I.first_echo_points(p, r) for p, r in zip(passes, r0)])
    n_nadir = len(pts)
    if args.bank_start:  # where the sides echo at different ranges, the nearer side's seabed rises: a bank
        pts = np.concatenate([pts] + [I.bank_points(p, r, top=args.bank_top) for p, r in zip(passes, r0)])
    n_bank = len(pts) - n_nadir
    n_far = 0
    if args.far_edge and not args.no_far_start:  # where a side's seabed ends for good, it has reached the water surface
        pts = np.concatenate([pts] + [I.far_edge_points(p, I.far_edge(p, theta, r), rise=args.far_rise)
                                      for p, r in zip(passes, r0)])
        n_far = len(pts) - n_nadir - n_bank
        log(f"far-edge start: {n_far} points at the water surface ({args.far_rise:.1f} m above the sonar)")
    first_return = FirstReturn(r0)
    log(f"first echoes found on {np.mean(np.concatenate([np.isfinite(r).ravel() for r in r0])):.1%} of ping-sides")
    beta = np.array([np.median(mesh.z_ref - pts[:n_nadir, 2])])
    if args.trend == "bowl":  # the mean depth rises away from the tracks to a rim, at most to the water surface
        tracks = np.concatenate([mesh.to_local(p.poses[:, :2]) for p in passes])
        off = pts[n_nadir:]
        s_off = cKDTree(tracks).query(np.asarray(mesh.to_local(off[:, :2])))[0] if len(off) else np.zeros(0)
        scale = args.bowl_scale
        if scale is None:  # the far edges' distance: there the seabed is at the surface
            scale = float(np.median(s_off[-n_far:])) if n_far else 30.0
        design = PR.bowl_design(mesh, tracks, scale)
        top = beta[0] - args.far_rise  # a rise that brings the rim to the water surface
        rise = 0.0
        if len(off):  # least squares of the points' depths on the bowl's column
            c = -np.minimum(s_off, scale) ** 2 / scale**2
            res = (mesh.z_ref - off[:, 2]) - beta[0]
            rise = float(np.sum(c * res) / max(np.sum(c**2), 1e-12))
        beta = np.array([beta[0], float(np.clip(rise, 0.0, top))])
        log(f"bowl trend: depth {beta[0]:.2f} m under the tracks, rising {beta[1]:.2f} m (least squares {rise:.2f}) to the rim "
            f"at {scale:.1f} m, from {len(off)} points off the tracks")
    d = I.depths_from_points(mesh, pts, prior_of(beta))
    log(f"first-echo start: {n_nadir} points below the tracks and {len(pts) - n_nadir} on banks, trend {np.round(beta, 3)}, "
        f"depth {np.percentile(d, 5):.1f}..{np.percentile(d, 95):.1f} m")
    if args.start_from is not None:  # the depths alone: is a given seabed a fixed point of the fit
        mesh0, d0, _ = load_depths(args.start_from)
        assert (mesh0.n_rows, mesh0.n_cols, mesh0.h) == (mesh.n_rows, mesh.n_cols, mesh.h), "--start-from: another mesh"
        d = np.asarray(d0, dtype=float)
        log(f"start depths from {args.start_from}: {np.percentile(d, 5):.1f}..{np.percentile(d, 95):.1f} m")
    shape, eps = None, None
    if args.init is not None:  # continue a saved run: its depths, trend, and the parameters of its last level
        mesh0, d0, ex = load_depths(args.init)
        assert (mesh0.n_rows, mesh0.n_cols, mesh0.h) == (mesh.n_rows, mesh.n_cols, mesh.h), "--init: another mesh"
        k0, to = int(ex["k"]), theta_from(ex)
        d, beta = np.asarray(d0, dtype=float), np.asarray(ex["beta"], dtype=float)
        theta = dataclasses.replace(theta, eta=np.asarray(to.eta) * k0, zeta=np.asarray(to.zeta) * k0, ell=to.ell,
                                    log_kappa_mean=to.log_kappa_mean, log_kappa_std=to.log_kappa_std,
                                    beta0=to.beta0, omega=to.omega, gain_db=to.gain_db)
        shape, eps = float(to.L), np.asarray(to.eps)
        log(f"continuing from {args.init} (level k = {k0}): depth {np.percentile(d, 5):.1f}..{np.percentile(d, 95):.1f} m, "
            f"shape {shape:.2f}, spike rates {eps.round(3)}")
    psi_prior = (psi_of(theta), PSI_SD)
    psi_held = PSI_FREE_BEAM if args.free_beam else np.ones((2, 3), bool)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_depths(args.out.with_name(args.out.stem + "_start.npz"), mesh, d, beta=beta)

    ratio_kappa = None
    if args.kappa_from is not None:  # a twin's true per-ping-side reflectivities, without the held-out pings
        zk = np.load(args.kappa_from)
        ratio_kappa = []
        for i, p in enumerate(passes):
            lk = zk[f"{i}/log_kappa"]
            if args.hold_out > 0:
                lk = lk[np.arange(len(lk)) % args.hold_out != args.hold_out // 2]
            assert len(lk) == p.n_pings, f"--kappa-from: pass {i} has {len(lk)} reflectivities for {p.n_pings} pings"
            ratio_kappa.append(lk)
        log(f"ratio match reflectivities from {args.kappa_from}, held")
    if args.freeze_plugins:
        log("plug-ins set in round 0 and frozen")

    # coarse to fine
    out, xi = None, None
    refl = None if args.no_field or args.match != "field" else Reflectivity(mesh, args.rho_xi, args.sigma_xi)
    if args.xi_from is not None and refl is not None:  # the field starts at, and has as its prior mean, a saved one
        xi = np.asarray(load_depths(args.xi_from)[2]["xi"], dtype=float)
        refl = dataclasses.replace(refl, mean=xi)
        log(f"reflectivity from {args.xi_from}: sd {xi.std():.2f}, held with prior sd {args.sigma_xi}")
    ratio = (RatioMatch(cell=args.cell, model_sd=args.model_sd, cells=args.cells, per_step=args.per_step,
                        min_bins=args.min_visit_bins)
             if args.match == "ratio" else None)
    log(f"match: {args.match}" + (f" ({ratio.describe(mesh)}, model error sd {args.model_sd})" if ratio else ""))
    state = {"moves": moves, "hold_out": args.hold_out, "match": args.match, "cells": args.cells, "cell": args.cell,
             "visits_every_step": args.per_step, "model_sd": args.model_sd}
    for li, (k, rounds, inner) in enumerate(levels):
        cp = [coarsen_pass(p, k) for p in passes]
        th = coarsen_theta(theta, k, looks=shape)  # the first level starts from independent bins
        if args.hold_shape is not None:
            th = dataclasses.replace(th, L=args.hold_shape)
        if args.hold_eps is not None:
            th = dataclasses.replace(th, eps=np.asarray(args.hold_eps, dtype=float))
        if eps is not None:
            th = dataclasses.replace(th, eps=eps)
        u = u_grid(cp[0].n_bins, cp[0].dr, du=max(0.005, cp[0].dr / 3))
        log(f"level k = {k}: {cp[0].n_bins} bins of {cp[0].dr * 100:.1f} cm, {len(u)} samples per side")
        extra = {}
        if li == len(levels) - 1:
            extra["laplace_samples"] = 100
        out = infer(cp, mesh, prior_of(beta), th, d, beta, u, rounds=rounds, inner=inner, calib_every=50,
                    chunk=chunk, psi_prior=psi_prior, psi_held=psi_held, refl=refl, xi0=xi,
                    first_return=first_return, min_range=TVG.MIN_RANGE, fit_shape=args.hold_shape is None,
                    horizon=Horizon() if args.horizon else None, mode_grid=MODE_GRID, shadow_stop=False, temper=args.temper[0] if len(args.temper) == 1 else args.temper,
                    field_steps=FIELD_STEPS,
                    kappa_std=args.kappa_std or None, far_edge=args.far_edge, far_extent=args.far_extent, ratio=ratio,
                    coarse=args.coarse, slope_seen=not args.slope_everywhere, slope_coarse=args.slope_coarse, shared_gain=args.shared_gain,
                    ratio_kappa=ratio_kappa, freeze=args.freeze_plugins, onset_after=args.onset_after,
                    onset_predicted=args.onset_predicted,
                    plug_depths=None if args.plugins_at is None else load_depths(args.plugins_at)[1],
                    log=log, **extra)
        d, beta, xi = out["d"], out["beta"], out["xi"]
        to = out["theta"]
        theta = dataclasses.replace(theta, eta=np.asarray(to.eta) * k, zeta=np.asarray(to.zeta) * k, ell=to.ell,
                                    log_kappa_mean=to.log_kappa_mean, log_kappa_std=to.log_kappa_std,
                                    beta0=to.beta0, omega=to.omega, gain_db=to.gain_db)
        shape, eps = to.L, np.asarray(to.eps)
        psi = out["psi"]
        state.update(k=k, **theta_arrays(to), **gn_history(out))
        save_depths(args.out.with_name(f"{args.out.stem}_k{k}.npz"), mesh, d, beta=beta, psi=psi,
                    **({} if xi is None else {"xi": xi}), **state)
        log(f"level k = {k} done: trend {np.round(beta, 3)}; beam centre {np.degrees(psi[:, 0]).round(1)}, "
            f"width {np.degrees(psi[:, 1]).round(1)} deg; shape {shape:.2f}, spike rates {eps.round(3)}")

    assert out is not None
    save_depths(args.out, mesh, d, beta=beta, sd_d=out["sd_d"], sd_beta=out["sd_beta"], psi=out["psi"], **({} if xi is None else {"xi": xi}),
                **{k: out[k] for k in ("sd_psi", "sd_xi", "cell_key", "log_kappa_cell", "cell_spread") if k in out},
                **state)
    if args.save_precision:
        save_precision(args.out, out, mesh)
    if args.sweep:
        sweep(args.out, out, mesh, d, beta, args.sweep, args.sweep_from,
              bands=[tuple(float(x) for x in b.split(":")) for b in args.sweep_bands] if args.sweep_bands else None,
              passes=passes)
    if args.probe:
        probe(args.out, out, mesh, d, passes)
    if args.vertex_probe:
        vertex_probe(args.out, out, mesh, d, passes, args.vertex_probe)
    if args.term_probe:
        term_probe(args.out, out, mesh, d, beta, passes, args.term_probe)
    if args.step_probe:
        step_probe(args.out, out, mesh, d, beta, cp, args.step_probe, coarse=args.coarse, ratio=ratio,
                   hold_near=args.step_probe_hold_near, parts_only=args.step_probe_parts_only)
    log(f"wrote {args.out}; total {(time.time() - t_start) / 60:.0f} min")

    # depth and uncertainty maps over the vertices the passes see
    from bbf.inference.loop import observed_vertices
    seen = observed_vertices(out["problem"], d)
    v = mesh.vertices + np.asarray(mesh.origin)
    fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, val, title, cmap in ((axs[0], d, "depth below z_ref (m)", "viridis_r"),
                                 (axs[1], out["sd_d"], "Laplace standard deviation (m)", "magma")):
        sc = ax.scatter(v[seen, 0], v[seen, 1], c=val[seen], s=1, cmap=cmap)
        fig.colorbar(sc, ax=ax, label=title)
        for p in passes:
            ax.plot(p.poses[:, 0], p.poses[:, 1], "w", lw=0.8)
        ax.set_aspect("equal")
        ax.set_title(title)
    fig.tight_layout()
    Path("figs").mkdir(exist_ok=True)
    fig.savefig(Path("figs") / (args.out.stem + "_map.png"), dpi=130)
    log("wrote map")


if __name__ == "__main__":
    main()
