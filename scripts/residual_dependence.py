#!/usr/bin/env python3
r"""Dependence of the intensity residuals between bins: along range, across pings, at the truth and at a fit.

Usage: python scripts/residual_dependence.py TWIN.npz TRUTH.npz FIT.npz --beam-response BEAM.npz
       [--stretch PASS A B ...] [--level 27] [--out figs/<fit>_dependence.png]

On stretches of the twin's passes, averaged over `--level` bins as the fit sees them, the residual
:math:`e = \log y - \log \bar I` is formed for every scored-looking bin (past the first echo, measured mean
above the water-column floor) with :math:`\bar I` predicted
(`predicted_view.py`'s model) at the truth (true depths, field and reflectivities: the residual is then noise and
model mismatch only) and at the fit (its depths, no field, each ping side's reflectivity refitted by least squares).

Printed per case: the residual variance and that of the gamma noise alone (:math:`\psi_1(L)` for shape L), the
autocorrelation of :math:`e` along range at lags of 1, 2, 5, 10, 20 averaged bins and across pings at lags of 1, 2,
5, 10, 20 pings (same range bin), and the share of the residual variance that survives smoothing over about 5 m of
range and 10 pings (the long-scale part a shared error would have to carry), separately on bright and dark bins
(predicted mean above and below its median over the stretch). Plots the autocorrelation curves.
"""
import argparse
import dataclasses
from pathlib import Path

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from infer import load_passes  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402
from scipy.special import polygamma  # noqa: E402
from theta_io import theta_from  # noqa: E402

from bbf.inference.multiscale import coarsen_pass  # noqa: E402
from bbf.inference.objective import Problem, render  # noqa: E402
from bbf.io import load_depths  # noqa: E402
from bbf.match import Reflectivity  # noqa: E402
from bbf.ping import u_grid  # noqa: E402
from bbf.ping.factor import background, bin_ranges, log_gain  # noqa: E402

jax.config.update("jax_enable_x64", True)
LAGS = (1, 2, 5, 10, 20)


def acf(e: np.ndarray, m: np.ndarray, axis: int, lag: int) -> float:
    """Correlation of e with itself shifted by `lag` along `axis`, over pairs where both are in mask m."""
    sl0 = [slice(None)] * e.ndim
    sl1 = [slice(None)] * e.ndim
    sl0[axis], sl1[axis] = slice(0, -lag), slice(lag, None)
    a, b = e[tuple(sl0)], e[tuple(sl1)]
    ok = m[tuple(sl0)] & m[tuple(sl1)]
    if ok.sum() < 100:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("twin", type=Path)
    ap.add_argument("truth", type=Path)
    ap.add_argument("fit", type=Path)
    ap.add_argument("--beam-response", type=Path, required=True)
    ap.add_argument("--stretch", type=int, nargs="+", default=[0, 1000, 1300, 3, 600, 900],
                    help="triples PASS A B of ping ranges")
    ap.add_argument("--level", type=int, default=27)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    allp = load_passes(args.twin, None)
    zt = np.load(args.twin)
    mesh, dt, ext = load_depths(args.truth)
    _, df, exf = load_depths(args.fit)
    br = np.load(args.beam_response)
    th = dataclasses.replace(theta_from(exf), beam_knots=br["beam_knots"], beam_log=br["beam_log"])
    L = float(th.L)
    st = args.stretch
    cases = {"truth": [], "fit": []}
    for i in range(0, len(st), 3):
        pi, a, b = st[i:i + 3]
        ps = allp[pi]
        ps = dataclasses.replace(ps, poses=ps.poses[a:b], y=ps.y[a:b], t=ps.t[a:b],
                                 power=None if ps.power is None else ps.power[a:b])
        lk = zt[f"{pi}/log_kappa"][a:b]
        cp = coarsen_pass(ps, args.level)
        pb = Problem(mesh=mesh, prior=None, theta=th, poses=[cp.local_poses(mesh.origin)], y=[cp.y],
                     labels=[np.zeros((cp.n_pings, 2, cp.n_bins // th.block), bool)],
                     u=u_grid(cp.n_bins, cp.dr, du=max(0.005, cp.dr / 3)), dr=cp.dr, chunk=32,
                     refl=Reflectivity(mesh, 2.0, 1.0))
        r = np.asarray(bin_ranges(cp.n_bins, cp.dr))
        off = cp.log_power()
        for name, S, u in (("truth", render(pb, dt, None, ext["xi"])[0], lk), ("fit", render(pb, df, None, None)[0], None)):
            for c in (0, 1):
                g = np.exp(np.asarray(log_gain(r, th.at(c).gain_db)))
                bg = np.asarray(background(th, c, r[None, :], off[:, None]))
                if u is None:  # each ping side's reflectivity refitted by least squares
                    num = np.clip(cp.y[:, c] - g[None] * bg, 0, None).sum(1)
                    uc = np.log(np.maximum(num, 1e-300) / np.maximum((g[None] * S[:, c]).sum(1), 1e-300))
                else:
                    uc = u[:, c]
                Ib = g[None] * (np.exp(uc)[:, None] * S[:, c] + bg)
                y = cp.y[:, c]
                floor = g[None] * bg
                m = (y > 3 * floor) & (S[:, c] > 0) & np.isfinite(np.log(np.maximum(y, 1e-300)))
                e = np.where(m, np.log(np.maximum(y, 1e-300)) - np.log(Ib), 0.0)
                cases[name].append((e, m, np.log(np.maximum(Ib, 1e-300)), cp.dr))

    print(f"gamma noise alone: var of log y {float(polygamma(1, L)):.3f} (shape {L:.1f})")
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for name, blocks in cases.items():
        for part in ("bright", "dark"):
            var, lr, lp, keep = [], {k: [] for k in LAGS}, {k: [] for k in LAGS}, []
            for e, m, lI, dr in blocks:
                med = np.median(lI[m])
                mm = m & ((lI >= med) if part == "bright" else (lI < med))
                var.append(e[mm])
                for k in LAGS:
                    lr[k].append(acf(e, mm, 1, k))
                    lp[k].append(acf(e, mm, 0, k))
                nr = max(1, int(round(5.0 / dr)))
                num = uniform_filter(np.where(mm, e, 0.0), size=(10, nr))
                den = uniform_filter(mm.astype(float), size=(10, nr))
                sm = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
                keep.append(sm[mm & np.isfinite(sm)])
            v = np.concatenate(var)
            ks = np.concatenate(keep)
            ar = [np.nanmean(lr[k]) for k in LAGS]
            apg = [np.nanmean(lp[k]) for k in LAGS]
            print(f"{name:5s} {part:6s}: n {len(v)}, residual mean {v.mean():+.3f}, var {v.var():.3f}; "
                  f"var of the 5 m x 10 ping smooth {ks.var():.3f} ({ks.var() / v.var():.0%} of it)")
            print(f"   along range, lags {LAGS} bins: " + " ".join(f"{x:+.2f}" for x in ar))
            print(f"   across pings, lags {LAGS}:     " + " ".join(f"{x:+.2f}" for x in apg))
            ls = "-" if name == "fit" else "--"
            axs[0].plot(LAGS, ar, ls, marker="o", label=f"{name}, {part}")
            axs[1].plot(LAGS, apg, ls, marker="o", label=f"{name}, {part}")
    axs[0].set_title("residual autocorrelation along range (lag in averaged bins)")
    axs[1].set_title("residual autocorrelation across pings (lag in pings)")
    for ax in axs:
        ax.set_xscale("log")
        ax.axhline(0, color="k", lw=0.5)
        ax.legend(fontsize=8)
    out = args.out or Path("figs") / f"{args.fit.stem}_dependence.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
