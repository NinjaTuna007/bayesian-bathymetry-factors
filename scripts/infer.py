#!/usr/bin/env python3
r"""Bathymetry from side-scan sonar: the depths of passes written by `scripts/legs.py` (or a twin of them).

Usage: python scripts/infer.py PASSES.npz [--out runs/<name>.npz] [--hold-out N] [--beam-response FILE.npz]
       [--hold-shape L --hold-eps PORT STBD] [--save-precision] [--levels K:ROUNDS:STEPS ...] [--temper TAU ...] [--gtsam]

1. Mesh over the passes (h = 1 m, 10 m buffer); :math:`z_\mathrm{ref}` = median sonar height. The passes
   stay where the navigation has them.
2. Start: the later first echo of each ping gives the depth under the track; the prior is a
   constant mean (the median depth under the tracks) plus an :math:`\alpha = 2` Matérn field, and
   the start depths are its conditional mean given the points.
3. Each level averages k range bins and runs the outer loop (`bbf.inference.loop.infer`): labels
   against the water column's floor, refit of the spike parameters and the log-kappa prior, the ratio
   match on the one-ring cells of the mesh (reassigned after every step), Gauss--Newton with a coarse
   8 m step every other iteration; Laplace standard deviations at the end. The intensity likelihood is
   tempered by a schedule rising to 1 over the rounds (continuation).
4. The factors: the ping factor (gamma mixture with a spike, log-normal model error `--ping-model-sd`
   on each bin's prediction, facet law :math:`\cos^2\varphi + s^2` with :math:`s` = `--roughness`), the
   ratio match (model error `--model-sd`), the first-return factor, the horizon factor on the lit/dark
   labels (nothing scored beyond each ping-side's far edge, `--far-extent` 0), and the depth prior with a
   Student-t slope factor on the faces under a scored bin, measured from an 8 m surface refitted each
   round (`--slope-coarse`).

The gain is one fixed law for both sides and the background follows the range and the transmit power as
the water column does (`scripts/tvg_theta.py`); blocks nearer than `MIN_RANGE` are left out. The beam is
held at the 3DSS defaults with the measured correction of `--beam-response`. On a twin, whose generator's
shape and spike rates are known, `--hold-shape` and `--hold-eps` hold them; on real data they are fitted.

`--hold-out N` leaves every N-th ping out of the fit, to score. `--save-precision` also writes the
Laplace precision and the seen vertices the scoring scripts read (`scripts/twin_eval.py`,
`scripts/slope_eval.py`, `scripts/joint_nees.py`).

`--gtsam` runs the Gauss--Newton steps and the Laplace step on a GTSAM factor graph (`bbf_gtsam`): the same
steps, and exact marginals in place of the Monte Carlo estimate.

Uses only the intensities and the navigation; the 3DSS bathymetry is never read.
"""
import argparse
import dataclasses
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import tvg_theta as TVG
from prototype_theta import EPS, L_SHAPE
from theta_io import theta_arrays

from bbf import prior as PR
from bbf.inference import init as I
from bbf.inference.loop import infer
from bbf.inference.multiscale import coarsen_pass, coarsen_theta
from bbf.io import Pass, save_depths
from bbf.match import RatioMatch
from bbf.ping import Theta, u_grid
from bbf.ping.first_return import FirstReturn
from bbf.ping.horizon import Horizon

jax.config.update("jax_enable_x64", True)

H_MESH, BUFFER = 1.0, 10.0
RHO, SIGMA, ALPHA = 5.0, 8.0, 2
SLOPE, SLOPE_NU = 0.4, 1.0  # scale and degrees of freedom of the Student-t slope factor (`bbf.prior.Prior.slope`)
KAPPA_STD = 0.2  # sd of a ping-side's log gain about its side's mean: the measured ping-to-ping jitter
SIGMA_BETA = np.array([[100.0]])  # the constant mean: sd 10 m about the median first-echo depth
LEVELS = ["27:4:8"]  # bins averaged, rounds, Gauss-Newton steps
TEMPER = [0.1, 0.3, 1.0]  # per round, the last repeated
MODE_GRID = 49  # starts of each log-kappa mode search


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_passes(path):
    """The passes written by legs.py (all of them)."""
    z = np.load(path)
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
    ap.add_argument("passes", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/inference.npz"))
    ap.add_argument("--hold-out", type=int, default=0, help="leave every N-th ping out of the fit (0: none)")
    ap.add_argument("--levels", nargs="+", default=LEVELS, metavar="K:ROUNDS:STEPS",
                    help="bins averaged, rounds and Gauss-Newton steps per level")
    ap.add_argument("--temper", type=float, nargs="+", default=TEMPER, metavar="TAU",
                    help="factor on the intensity log likelihood, one per round (continuation), the last repeated")
    ap.add_argument("--h", type=float, default=H_MESH, help="mesh spacing (m)")
    ap.add_argument("--alpha", type=int, default=ALPHA, choices=(2, 3), help="SPDE order of the depth prior")
    ap.add_argument("--slope", type=float, default=SLOPE, help="scale of the slope factor on each face's depth gradient")
    ap.add_argument("--slope-nu", type=float, default=SLOPE_NU, help="degrees of freedom of the Student-t slope factor")
    ap.add_argument("--slope-coarse", type=float, default=8.0, metavar="M",
                    help="the slope factor measures gradients from a surface on an M m grid fitted to the depths each "
                         "round: roughness below M m is penalized, the coarse relief is left to the Matern prior (0: off)")
    ap.add_argument("--slope-everywhere", action="store_true",
                    help="apply the slope factor on every face (default: only on faces under a scored bin, "
                         "so that unseen seabed is left to the Matern field and stays uncertain)")
    ap.add_argument("--kappa-std", type=float, default=KAPPA_STD, help="sd of a ping-side's log gain about its side's mean; 0: fitted")
    ap.add_argument("--beam-response", type=Path, metavar="FILE.npz",
                    help="each side's measured correction to the Gaussian beam in beam angle (scripts/beam_response.py), held")
    ap.add_argument("--model-sd", type=float, default=0.5,
                    help="ratio match: sd of the model error on a visit's log prediction (0: speckle alone)")
    ap.add_argument("--min-visit-bins", type=int, default=3,
                    help="ratio match: bins a visit needs; smaller visits stay in the ping factor")
    ap.add_argument("--ping-model-sd", type=float, default=0.5, metavar="S",
                    help="log-normal model error on each bin's prediction in the ping factor: shape L / (1 + L S^2)")
    ap.add_argument("--roughness", type=float, default=0.1, metavar="S",
                    help="facet law cos^2(phi) + S^2 in place of cos^2(phi) (0: pure Lambert)")
    ap.add_argument("--onset-after", type=float, default=1.0, metavar="M",
                    help="leave out of both intensity factors the bins within M m past each ping side's first echo")
    ap.add_argument("--coarse", type=float, nargs="+", default=[8.0], metavar="M",
                    help="alternate the damped step with an undamped step on a depth grid of this spacing (m); several: taken in turn")
    ap.add_argument("--far-extent", type=float, default=0.0, metavar="M",
                    help="metres beyond each ping-side's far edge whose dark blocks the horizon factor scores")
    ap.add_argument("--hold-shape", type=float, metavar="L",
                    help="gamma shape of the bins at every level, held instead of fitted (a twin's generator's)")
    ap.add_argument("--hold-eps", type=float, nargs=2, metavar=("PORT", "STBD"),
                    help="spike rate of a level's bins per side, held (with --hold-shape); default: the prototype's per bin, coarsened")
    ap.add_argument("--save-precision", action="store_true",
                    help="also write the Laplace precision (<out>_H.npz) and the seen vertices (<out>_seen.npz)")
    ap.add_argument("--gtsam", action="store_true",
                    help="run the Gauss-Newton and Laplace steps on a GTSAM factor graph (bbf_gtsam)")
    args = ap.parse_args()
    chunk = 32 if jax.default_backend() == "cpu" else 256
    log(f"JAX on {jax.default_backend()}, {chunk} pings per batch")
    t_start = time.time()

    levels = [tuple(int(v) for v in lv.split(":")) for lv in args.levels]
    passes = [kept(p, args.hold_out) for p in load_passes(args.passes)]
    theta = Theta(noise=TVG.NOISE, L=L_SHAPE, eps=EPS, eta=10 * TVG.NOISE, zeta=100 * TVG.NOISE, ell=2.0,
                  log_kappa_mean=TVG.LOG_KAPPA_MEAN, log_kappa_std=2.0, gain_db=TVG.GAIN_DB,
                  noise_slope=TVG.NOISE_SLOPE, noise_power=TVG.NOISE_POWER,
                  model_sd=args.ping_model_sd, roughness=args.roughness)
    if args.beam_response is not None:
        br = np.load(args.beam_response)
        theta = dataclasses.replace(theta, beam_knots=br["beam_knots"], beam_log=br["beam_log"])
        log(f"beam response from {args.beam_response}: {len(br['beam_knots'])} knots, range {np.ptp(br['beam_log'], axis=1).round(2)} log units")
    log(f"ping factor: model error sd {args.ping_model_sd}, shape L / (1 + L s^2); facet law cos^2 + {args.roughness}^2")
    mesh = I.mesh_for_passes(passes, h=args.h, buffer=BUFFER)
    log(f"{sum(p.n_pings for p in passes)} pings in {len(passes)} passes; mesh {mesh.n_vertices} vertices, "
        f"z_ref {mesh.z_ref:.2f}")

    def prior_of(beta):
        return PR.Prior(mesh, RHO, SIGMA, mu_beta=beta, Sigma_beta=SIGMA_BETA, alpha=args.alpha,
                        slope=args.slope, slope_nu=args.slope_nu)

    # start: first echoes under the tracks, the GMRF conditional mean elsewhere
    r0 = [I.first_echo(p, theta) for p in passes]
    pts = np.concatenate([I.first_echo_points(p, r) for p, r in zip(passes, r0)])
    first_return = FirstReturn(r0)
    log(f"first echoes found on {np.mean(np.concatenate([np.isfinite(r).ravel() for r in r0])):.1%} of ping-sides")
    beta = np.array([np.median(mesh.z_ref - pts[:, 2])])
    d = I.depths_from_points(mesh, pts, prior_of(beta))
    log(f"first-echo start: {len(pts)} points below the tracks, trend {np.round(beta, 3)}, "
        f"depth {np.percentile(d, 5):.1f}..{np.percentile(d, 95):.1f} m")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_depths(args.out.with_name(args.out.stem + "_start.npz"), mesh, d, beta=beta)

    # coarse to fine
    out, shape, eps = None, None, None
    ratio = RatioMatch(model_sd=args.model_sd, cells="ring", per_step=True, min_bins=args.min_visit_bins)
    drivers = {}
    if args.gtsam:  # imported only here: gtsam is an optional dependency
        from bbf_gtsam.gauss_newton import gauss_newton as gtsam_gauss_newton
        from bbf_gtsam.laplace import laplace as gtsam_laplace
        drivers = {"gn": gtsam_gauss_newton, "lap": gtsam_laplace}
        log("driver: GTSAM (bbf_gtsam)")
    log(f"match: ratio ({ratio.describe(mesh)}, model error sd {args.model_sd})")
    state = {"hold_out": args.hold_out, "model_sd": args.model_sd}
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
        out = infer(cp, mesh, prior_of(beta), th, d, beta, u, rounds=rounds, inner=inner, calib_every=50,
                    chunk=chunk, first_return=first_return, min_range=TVG.MIN_RANGE, fit_shape=args.hold_shape is None,
                    horizon=Horizon(), mode_grid=MODE_GRID, temper=args.temper, kappa_std=args.kappa_std or None,
                    far_edge=True, far_extent=args.far_extent, ratio=ratio, coarse=args.coarse,
                    slope_seen=not args.slope_everywhere, slope_coarse=args.slope_coarse or None,
                    onset_after=args.onset_after, laplace_samples=100 if li == len(levels) - 1 else 0, log=log,
                    **drivers)
        d, beta = out["d"], out["beta"]
        to = out["theta"]
        theta = dataclasses.replace(theta, eta=np.asarray(to.eta) * k, zeta=np.asarray(to.zeta) * k, ell=to.ell,
                                    log_kappa_mean=to.log_kappa_mean, log_kappa_std=to.log_kappa_std,
                                    beta0=to.beta0, omega=to.omega, gain_db=to.gain_db)
        shape, eps = to.L, np.asarray(to.eps)
        state.update(k=k, **theta_arrays(to), **gn_history(out))
        save_depths(args.out.with_name(f"{args.out.stem}_k{k}.npz"), mesh, d, beta=beta, **state)
        log(f"level k = {k} done: trend {np.round(beta, 3)}; shape {shape:.2f}, spike rates {eps.round(3)}")

    assert out is not None
    save_depths(args.out, mesh, d, beta=beta, sd_d=out["sd_d"], sd_beta=out["sd_beta"],
                **{k: out[k] for k in ("cell_key", "log_kappa_cell", "cell_spread") if k in out}, **state)
    if args.save_precision:
        save_precision(args.out, out, mesh)
    log(f"wrote {args.out}; total {(time.time() - t_start) / 60:.0f} min")

    # depth and uncertainty maps over the vertices of the scored faces
    seen = np.zeros(mesh.n_vertices, bool)
    if "scored_faces" in out:
        seen[np.asarray(mesh.triangles)[out["scored_faces"]].ravel()] = True
    else:
        seen[:] = True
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
