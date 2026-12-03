#!/usr/bin/env python3
r"""Paper figure: the 3DSS reference depth, a run's depth and its posterior sd, with the tracks drawn over each.

Usage: python article_fig_scripts/paper_map.py RUN.npz PASSES.npz POINTS.npz|POINTS.npy [--out ../article/figs/depth_map.pdf]
       [--width 7.16]

The reference (evaluation only) is the 3DSS points averaged per mesh vertex (`twin_eval.reference_on_mesh`).
The run's panels show every vertex within sonar reach of a track, opaque where the reference has depth and
with opacity `--outside-alpha` elsewhere. Depths are below the
run's :math:`z_\mathrm{ref}`, the median sonar height. Coordinates are east and north in meters from the lower
left corner of the drawn area. The sd panel is on a log scale, so seen ground (centimeters) and unseen ground
(meters) both show.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.tri import Triangulation
from scipy.spatial import KDTree

from bbf.io import load_depths

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))  # run_map, twin_eval
from run_map import reach_of, tracks_of
from twin_eval import reference_on_mesh


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("passes", type=Path)
    ap.add_argument("points", type=Path, help="3DSS points: reference_3dss.py output (xyz) or an (m, 3) .npy")
    ap.add_argument("--out", type=Path, default=Path("figs/depth_map.pdf"))
    ap.add_argument("--width", type=float, default=7.16, help="figure width in inches (IEEE two columns: 7.16)")
    ap.add_argument("--outside-alpha", type=float, default=0.7,
                    help="opacity of the run's panels where the reference has no depth, as a blend with white (0: not drawn)")
    args = ap.parse_args()

    mesh, d, ex = load_depths(args.run)
    pts = np.load(args.points)
    pts = pts["xyz"] if isinstance(pts, np.lib.npyio.NpzFile) else pts
    ref = reference_on_mesh(pts, mesh)
    tr = tracks_of(args.passes)
    v = mesh.vertices + np.asarray(mesh.origin)
    near = KDTree(np.concatenate(tr)).query(v, distance_upper_bound=reach_of(args.passes))[0] < np.inf
    onref = near & np.isfinite(ref)  # drawn opaque; the rest of the reach at --outside-alpha
    seen_f = args.run.with_name(f"{args.run.stem}_seen.npz")
    seen = np.load(seen_f)["count"] > 0 if seen_f.exists() else np.ones(len(d), bool)

    o = v[near | np.isfinite(ref)].min(axis=0)
    x, y = (v - o).T
    tri = np.asarray(mesh.triangles)

    def mesh_tri(keep):
        t = Triangulation(x, y, tri)
        t.set_mask(~keep[tri].all(axis=1))
        return t

    def faded(kw):  # the colormap blended with white: real transparency compounds where pixel-sized triangles overlap
        c = plt.get_cmap(kw["cmap"])(np.linspace(0, 1, 256))
        c[:, :3] = args.outside_alpha * c[:, :3] + (1 - args.outside_alpha)
        return {**kw, "cmap": ListedColormap(c)}

    lim = np.nanpercentile(np.concatenate([ref[np.isfinite(ref)], d[near & seen]]), [1, 99])
    fig, axs = plt.subplots(1, 3, figsize=(args.width, args.width * 0.36), sharex=True, sharey=True,
                            constrained_layout=True)
    kw = {"cmap": "viridis_r", "vmin": lim[0], "vmax": lim[1], "shading": "gouraud", "rasterized": True}
    fin = np.isfinite(ref)
    im = axs[0].tripcolor(mesh_tri(fin), np.nan_to_num(ref), **kw)
    axs[0].set_title("(a) 3DSS reference", fontsize=8)
    if args.outside_alpha > 0:
        axs[1].tripcolor(mesh_tri(near), d, **faded(kw))
    axs[1].tripcolor(mesh_tri(onref), d, **kw)
    axs[1].set_title("(b) our depth", fontsize=8)
    cb = fig.colorbar(im, cax=axs[1].inset_axes([1.03, 0, 0.05, 1]))  # as tall as the panel
    cb.set_label("depth below sonar (m)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    sd = ex["sd_d"]
    kw2 = {"cmap": "magma", "norm": LogNorm(vmin=0.03, vmax=10), "shading": "gouraud", "rasterized": True}
    if args.outside_alpha > 0:
        axs[2].tripcolor(mesh_tri(near), np.clip(sd, 0.02, None), **faded(kw2))
    im2 = axs[2].tripcolor(mesh_tri(onref), np.clip(sd, 0.02, None), **kw2)
    axs[2].set_title("(c) our standard deviation", fontsize=8)
    cb2 = fig.colorbar(im2, cax=axs[2].inset_axes([1.03, 0, 0.05, 1]))
    cb2.set_label("SD (m)", fontsize=7)
    cb2.ax.tick_params(labelsize=6)
    for ax in axs:
        for p in tr:
            ax.plot(p[:, 0] - o[0], p[:, 1] - o[1], color="w", lw=0.4)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        ax.set_xlabel("East (m)", fontsize=7)
    axs[0].set_ylabel("North (m)", fontsize=7)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight", pad_inches=0.02)  # no empty band above and below the equal-aspect panels
    print(f"wrote {args.out}; depth scale {lim.round(1)} m; seen {np.mean(seen[near]):.0%} of the vertices in reach, "
          f"{np.mean(onref[near]):.0%} of them with reference depth")


if __name__ == "__main__":
    main()
