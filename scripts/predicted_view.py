#!/usr/bin/env python3
r"""Observed against predicted intensities of a twin, at the truth and at a fit, for a stretch of one pass.

Usage: python scripts/predicted_view.py TWIN.npz TRUTH.npz FIT.npz --beam-response BEAM.npz [--pass 0]
       [--pings 1000 1300] [--level 27] [--out figs/<fit>_predicted.png]

TWIN.npz is a twin passes file with `<pass>/log_kappa` (`make_twin.py`), TRUTH.npz the state it was drawn from,
FIT.npz a run on it (its fitted sonar parameters are used for every prediction). The pass is averaged over
`--level` bins, as the fit sees it. Predicted mean :math:`\bar I = g\,(e^{u} S + N)` for four cases:

- truth: the true depths and reflectivity field, the true per-ping-side :math:`u` (the twin's own mean);
- fit, true :math:`u`: the fit's depths, no reflectivity field, the true :math:`u`;
- fit, refitted :math:`u`: the fit's depths, no field, each ping side's :math:`u` refitted by least squares
  on its bins (what a plug-in reflectivity can absorb);
- start, refitted :math:`u`: the same for the fit's start;
- truth with the twin's spikes: the truth's prediction plus the expected spike energy the twin draws per fine
  bin, :math:`\epsilon\, g\, (\eta + \zeta e^{-r/\lambda})` at the twin's full-resolution spike parameters,
  with the twin's background: the expected mean of the twin's data.

Top: waterfalls of :math:`\log_{10}` intensity (pings down, slant range across, port mirrored left). Middle: the
log ratio observed over predicted. Bottom: the mean :math:`\log` intensity per range bin over the stretch, by side.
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
from prototype_theta import EPS, L_SHAPE  # noqa: E402
from theta_io import theta_from  # noqa: E402
import tvg_theta as TVG  # noqa: E402

from bbf.inference.multiscale import coarsen_pass, coarsen_theta  # noqa: E402
from bbf.inference.objective import Problem, render  # noqa: E402
from bbf.io import load_depths  # noqa: E402
from bbf.match import Reflectivity  # noqa: E402
from bbf.ping import Theta, u_grid  # noqa: E402
from bbf.ping.factor import background, bin_ranges, log_gain  # noqa: E402

jax.config.update("jax_enable_x64", True)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("twin", type=Path)
    ap.add_argument("truth", type=Path)
    ap.add_argument("fit", type=Path)
    ap.add_argument("--beam-response", type=Path, required=True)
    ap.add_argument("--pass", dest="pas", type=int, default=0)
    ap.add_argument("--pings", type=int, nargs=2, default=[1000, 1300])
    ap.add_argument("--level", type=int, default=27)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    ps = load_passes(args.twin, None)[args.pas]
    lk = np.load(args.twin)[f"{args.pas}/log_kappa"]
    a, b = args.pings
    ps = dataclasses.replace(ps, poses=ps.poses[a:b], y=ps.y[a:b], t=ps.t[a:b],
                             power=None if ps.power is None else ps.power[a:b])
    lk = lk[a:b]
    cp = coarsen_pass(ps, args.level)
    mesh, dt, ext = load_depths(args.truth)
    _, df, exf = load_depths(args.fit)
    _, d0, _ = load_depths(args.fit.with_name(f"{args.fit.stem}_start.npz"))
    br = np.load(args.beam_response)
    th = dataclasses.replace(theta_from(exf), beam_knots=br["beam_knots"], beam_log=br["beam_log"])
    th = coarsen_theta(th, 1)  # the run saved the theta of its last level's means
    pb = Problem(mesh=mesh, prior=None, theta=th, poses=[cp.local_poses(mesh.origin)], y=[cp.y],
                 labels=[np.zeros((cp.n_pings, 2, cp.n_bins // th.block), bool)],
                 u=u_grid(cp.n_bins, cp.dr, du=max(0.005, cp.dr / 3)), dr=cp.dr, chunk=32,
                 refl=Reflectivity(mesh, 2.0, 1.0))
    r = np.asarray(bin_ranges(cp.n_bins, cp.dr))
    off = cp.log_power()

    def mean(S, u):
        out = np.zeros_like(S)
        for c in (0, 1):
            g = np.exp(np.asarray(log_gain(r, th.at(c).gain_db)))
            bg = np.asarray(background(th, c, r[None, :], off[:, None]))
            out[:, c] = g[None] * (np.exp(u[:, c])[:, None] * S[:, c] + bg)
        return out

    def refit_u(S):
        u = np.zeros((cp.n_pings, 2))
        for c in (0, 1):
            g = np.exp(np.asarray(log_gain(r, th.at(c).gain_db)))
            bg = np.asarray(background(th, c, r[None, :], off[:, None]))
            num = np.clip(cp.y[:, c] - g[None] * bg, 0, None).sum(1)
            den = (g[None] * S[:, c]).sum(1)
            u[:, c] = np.log(np.maximum(num, 1e-300) / np.maximum(den, 1e-300))
        return u

    S_t = render(pb, dt, None, ext["xi"])[0]
    S_f = render(pb, df, None, None)[0]
    S_0 = render(pb, d0, None, None)[0]
    full = Theta(noise=TVG.NOISE, L=L_SHAPE, eps=EPS, eta=10 * TVG.NOISE, zeta=100 * TVG.NOISE, ell=2.0,
                 log_kappa_mean=np.asarray(ext["theta_log_kappa_mean"]), log_kappa_std=0.2, gain_db=TVG.GAIN_DB,
                 noise_slope=TVG.NOISE_SLOPE, noise_power=TVG.NOISE_POWER)  # as make_twin.py draws the twin

    def twin_mean(S, u):  # the twin's expected mean per bin: its background and spike energy, at full resolution
        out = np.zeros_like(S)
        for c in (0, 1):
            st = full.at(c)
            g = np.exp(np.asarray(log_gain(r, st.gain_db)))
            bg = np.asarray(background(full, c, r[None, :], off[:, None]))
            spike = float(np.asarray(st.eps)) * g * (st.eta + st.zeta * np.exp(-r / st.ell))
            out[:, c] = g[None] * (np.exp(u[:, c])[:, None] * S[:, c] + bg) + spike[None]
        return out

    cases = [("truth (true u)", mean(S_t, lk)), ("truth, twin's spikes", twin_mean(S_t, lk)), ("fit, true u", mean(S_f, lk)),
             ("fit, refitted u", mean(S_f, refit_u(S_f))), ("start, refitted u", mean(S_0, refit_u(S_0)))]
    u_f, u_0 = refit_u(S_f), refit_u(S_0)
    print(f"refitted u minus true u, fit: mean {np.mean(u_f - lk, 0).round(2)}, sd {np.std(u_f - lk, 0).round(2)}; "
          f"start: mean {np.mean(u_0 - lk, 0).round(2)}, sd {np.std(u_0 - lk, 0).round(2)}")

    def img(I):  # port mirrored to the left of starboard
        return np.concatenate([I[:, 0, ::-1], I[:, 1]], axis=1)

    obs = cp.y
    lo, hi = np.percentile(np.log10(np.maximum(obs[obs > 0], 1e-30)), [2, 99])
    ext_ = [-r[-1], r[-1], cp.n_pings, 0]
    fig, axs = plt.subplots(3, 1 + len(cases), figsize=(5.2 * (1 + len(cases)), 14), constrained_layout=True)
    axs[0, 0].imshow(np.log10(np.maximum(img(obs), 1e-30)), aspect="auto", extent=ext_, vmin=lo, vmax=hi, cmap="gray")
    axs[0, 0].set_title("observed (twin)")
    for j, (name, I) in enumerate(cases, start=1):
        axs[0, j].imshow(np.log10(img(I)), aspect="auto", extent=ext_, vmin=lo, vmax=hi, cmap="gray")
        axs[0, j].set_title(f"predicted: {name}")
        lr = np.log(np.maximum(img(obs), 1e-30) / img(I))
        im = axs[1, j].imshow(lr, aspect="auto", extent=ext_, vmin=-2, vmax=2, cmap="RdBu_r")
        axs[1, j].set_title(f"log(observed / predicted): {name}")
    axs[1, 0].axis("off")
    fig.colorbar(im, ax=axs[1, 1:], shrink=0.8, label="log ratio")
    for c, ax in zip((0, 1), (axs[2, 0], axs[2, 1])):
        ax.plot(r, np.log(np.maximum(obs[:, c], 1e-30)).mean(0), "k", lw=1.5, label="observed")
        for name, I in cases:
            ax.plot(r, np.log(I[:, c]).mean(0), lw=1, label=name)
        ax.set_title(f"{('port', 'starboard')[c]}: mean log intensity over the stretch")
        ax.set_xlabel("slant range (m)")
        ax.legend(fontsize=8)
    for c, ax in zip((0, 1), (axs[2, 2], axs[2, 3])):
        for name, I in cases[1:]:
            ax.plot(r, (np.log(np.maximum(obs[:, c], 1e-30)) - np.log(I[:, c])).mean(0), lw=1, label=name)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{('port', 'starboard')[c]}: mean log(observed / predicted)")
        ax.set_xlabel("slant range (m)")
        ax.legend(fontsize=8)
    for ax in axs[2, 4:]:
        ax.axis("off")
    for ax in axs[:2].ravel():
        ax.set_xlabel("slant range (m), port left")
    fig.suptitle(f"{args.fit.stem}: pass {args.pas}, pings {a}-{b}, means of {args.level} bins")
    out = args.out or Path("figs") / f"{args.fit.stem}_predicted.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
