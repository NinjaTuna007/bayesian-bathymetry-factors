#!/usr/bin/env python3
r"""Depth and slope maps of a twin run: truth, start and fit, with the tracks drawn over each.

Usage: python scripts/twin_slope_map.py TRUTH.npz PASSES.npz RUN.npz [RUN.npz ...] [--seen SEEN.npz] [--out figs/<stem>_slopes.png]

Top row: depth below :math:`z_\mathrm{ref}` of the truth (the state the twin was drawn from, e.g.
`runs/shore_day0707.npz`), the first run's start (`<stem>_start.npz`) and the fit of every run, on one color scale. Bottom row: the
slope of every mesh face, the angle :math:`\arctan\lVert\nabla d(\triangle)\rVert` of its normal from the vertical,
on one color scale. Every vertex within sonar reach of a track is drawn; ground no scored bin reaches (from
`--seen`, else `<stem>_seen.npz`, else none) is faded. Prints the median face slope of truth, start and fit on
seen ground.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.tri import Triangulation
from run_map import reach_of, tracks_of
from scipy.spatial import KDTree

from bbf import mesh as M
from bbf.io import load_depths

FADE = 0.4  # blend of the faded (unseen) ground with white


def faded(name: str) -> ListedColormap:
    c = plt.get_cmap(name)(np.linspace(0, 1, 256))
    c[:, :3] = FADE * c[:, :3] + (1 - FADE)
    return ListedColormap(c)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("truth", type=Path)
    ap.add_argument("passes", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--seen", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    args.run = args.runs[0]
    mesh, d, _ = load_depths(args.run)
    _, d0, _ = load_depths(args.run.with_name(f"{args.run.stem}_start.npz"))
    fits = [(r.stem.replace("_day0707", ""), load_depths(r)[1]) for r in args.runs]
    _, dt, _ = load_depths(args.truth)
    tr = tracks_of(args.passes)
    v = mesh.vertices + np.asarray(mesh.origin)
    near = KDTree(np.concatenate(tr)).query(v, distance_upper_bound=reach_of(args.passes))[0] < np.inf
    seen_f = args.seen or args.run.with_name(f"{args.run.stem}_seen.npz")
    seen = np.load(seen_f)["count"] > 0 if seen_f.exists() else np.ones(len(d), bool)

    tri = np.asarray(mesh.triangles)
    o = v[near].min(axis=0)
    x, y = (v - o).T
    in_reach, f_seen = near[tri].all(axis=1), seen[tri].all(axis=1)

    def tris(keep):
        t = Triangulation(x, y, tri)
        t.set_mask(~keep)
        return t

    slope = {k: np.degrees(np.arctan(np.linalg.norm(np.asarray(M.face_gradient(mesh, z)), axis=1)))
             for k, z in [("truth", dt), ("start", d0)] + fits}
    for k, s in slope.items():
        print(f"{k:5s}: median face slope on seen ground {np.median(s[in_reach & f_seen]):5.1f} deg, "
              f"90 % {np.percentile(s[in_reach & f_seen], 90):5.1f} deg")

    lim = np.percentile(dt[near & seen], [1, 99])
    smax = np.percentile(slope["truth"][in_reach & f_seen], 99)
    cols = [("truth", dt), ("start", d0)] + fits
    fig, axs = plt.subplots(2, len(cols), figsize=(6 * len(cols), 10), sharex=True, sharey=True, constrained_layout=True)
    for j, (k, z) in enumerate(cols):
        kw = {"vmin": lim[0], "vmax": lim[1], "shading": "gouraud", "rasterized": True}
        axs[0, j].tripcolor(tris(in_reach), z, cmap=faded("viridis_r"), **kw)
        im = axs[0, j].tripcolor(tris(in_reach & f_seen), z, cmap="viridis_r", **kw)
        axs[0, j].set_title(f"{k}: depth below z_ref")
        kw = {"vmin": 0, "vmax": smax, "rasterized": True}
        axs[1, j].tripcolor(tris(in_reach), facecolors=slope[k], cmap=faded("magma"), **kw)
        im2 = axs[1, j].tripcolor(tris(in_reach & f_seen), facecolors=slope[k], cmap="magma", **kw)
        axs[1, j].set_title(f"{k}: slope, angle of the normal from vertical")
    fig.colorbar(im, ax=axs[0], label="depth (m)", shrink=0.8)  # pyright: ignore[reportPossiblyUnbound]  # cols is never empty
    fig.colorbar(im2, ax=axs[1], label="slope (deg)", shrink=0.8)  # pyright: ignore[reportPossiblyUnbound]
    for ax in axs.ravel():
        for p in tr:
            ax.plot(p[:, 0] - o[0], p[:, 1] - o[1], color="w", lw=0.4)
        ax.set_aspect("equal")
    fig.suptitle(f"{', '.join(r.stem for r in args.runs)} against {args.truth.stem} (unseen ground faded)")
    out = args.out or Path("figs") / f"{args.run.stem}_slopes.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
