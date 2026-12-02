#!/usr/bin/env python3
r"""Map of the ground the far-edge labels take away from the intensity terms.

Usage: python scripts/far_edge_map.py PASSES.npz TRUTH.npz FIT.npz --beam-response BEAM.npz
       [--level 27] [--hold-out 10] [--out figs/<fit>_far_edge.png]

Per ping-side of the passes (coarsened to `--level` as the fit sees them), the far edge
(`bbf.inference.init.far_edge`, from the measured intensities at the fit's theta) is the slant range beyond
which `--far-edge` labels every block dark; with `--far-extent 0` no term scores those blocks. Every curve
sample of the swath is traced onto a surface and its face counted as reached before the edge (scored ground)
or beyond it (cut). Done twice: on the truth (where the bins really land) and on the fit (where the model puts
them). A face reached only beyond the edge is constrained by no intensity because of the label.

Plots, per surface, the faces before the edge, cut by the edge, and never reached, over the truth's slope;
prints by side and distance from the track the share of the true correction (truth minus the fit's start,
squared) on cut faces' vertices.
"""
import argparse
import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from infer import kept, load_passes  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402
from run_map import tracks_of  # noqa: E402
from scipy.spatial import KDTree as cKDTree  # noqa: E402
from theta_io import theta_from  # noqa: E402

from bbf import mesh as M  # noqa: E402
from bbf.inference.init import far_edge, first_echo  # noqa: E402
from bbf.inference.multiscale import coarsen_pass  # noqa: E402
from bbf.io import load_depths  # noqa: E402
from bbf.mesh import locate  # noqa: E402
from bbf.ping import u_grid  # noqa: E402
from bbf.ping.geometry import trace  # noqa: E402

jax.config.update("jax_enable_x64", True)


def reach(mesh, d, passes, far, u, batch=256):
    """Per side, face hit counts (before the edge, beyond it) of all curve samples on depths d."""
    tris = jnp.asarray(mesh.triangles)
    dj = jnp.asarray(d, dtype=float)
    nf = len(mesh.triangles)
    out = np.zeros((2, 2, nf), np.int64)  # side, before/beyond, face
    for c in (0, 1):
        def one(pose, c=c):
            q = trace(mesh, dj, pose, c, u)
            tri, bary, inside = locate(mesh, q)
            z = mesh.z_ref - jnp.sum(dj[tris[tri]] * bary, axis=-1)
            r = jnp.sqrt(jnp.sum((q - pose[:2]) ** 2, axis=-1) + (z - pose[2]) ** 2)
            return tri, inside, r

        f = jax.jit(jax.vmap(one))
        for p, fe in zip(passes, far):
            P = p.local_poses(mesh.origin)
            for i in range(0, len(P), batch):
                Pb = np.asarray(P[i:i + batch])
                pad = np.concatenate([Pb, np.repeat(Pb[-1:], batch - len(Pb), axis=0)])
                tri, inside, r = (np.asarray(a)[: len(Pb)] for a in f(jnp.asarray(pad)))
                edge = np.nan_to_num(fe[i:i + len(Pb), c], nan=np.inf)[:, None]
                inside = inside & (r < p.n_bins * p.dr)
                for k, m in ((0, inside & (r < edge)), (1, inside & (r >= edge))):
                    np.add.at(out[c, k], tri[m], 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("passes", type=Path)
    ap.add_argument("truth", type=Path)
    ap.add_argument("fit", type=Path)
    ap.add_argument("--beam-response", type=Path, required=True)
    ap.add_argument("--level", type=int, default=27)
    ap.add_argument("--hold-out", type=int, default=10)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    mesh, df, ext = load_depths(args.fit)
    _, d0, _ = load_depths(args.fit.with_name(f"{args.fit.stem}_start.npz"))
    _, dt, _ = load_depths(args.truth)
    br = np.load(args.beam_response)
    th = dataclasses.replace(theta_from(ext), beam_knots=br["beam_knots"], beam_log=br["beam_log"])
    passes = [coarsen_pass(kept(p, args.hold_out), args.level) for p in load_passes(args.passes, None)]
    far = [far_edge(p, th, first_echo(p, th)) for p in passes]
    fr = [np.mean(np.concatenate([np.isfinite(f[:, c]) for f in far])) for c in (0, 1)]
    print(f"far edge on port {fr[0]:.0%}, starboard {fr[1]:.0%} of pings (the fit's log says 8%, 58%)")
    u = u_grid(passes[0].n_bins, passes[0].dr, du=max(0.005, passes[0].dr / 3))

    tri = np.asarray(mesh.triangles)
    v = mesh.vertices + np.asarray(mesh.origin)
    tr = tracks_of(args.passes)
    dist = cKDTree(np.concatenate(tr)).query(v)[0]
    c2 = (dt - d0) ** 2
    slope_t = np.degrees(np.arctan(np.linalg.norm(np.asarray(M.face_gradient(mesh, dt)), axis=1)))
    o = v[dist < 60].min(axis=0)
    x, y = (v - o).T
    cls = {}
    for name, d in (("truth", dt), ("fit", df)):
        h = reach(mesh, d, passes, far, u)
        before = (h[:, 0] > 0).any(0)
        beyond = (h[:, 1] > 0).any(0)
        cls[name] = np.where(before, 1, np.where(beyond, 2, 0))  # 1 scored, 2 cut by the edge, 0 not reached
        print(f"\non the {name}: faces before the edge {before.sum()}, cut (beyond only) {(beyond & ~before).sum()}")
        vb = np.zeros(mesh.n_vertices, bool)
        vb[tri[before].ravel()] = True
        vc = np.zeros(mesh.n_vertices, bool)
        vc[tri[beyond & ~before].ravel()] = True
        vc &= ~vb
        for c, side in ((0, "port"), (1, "starboard")):
            cut_c = np.zeros(mesh.n_vertices, bool)
            fc = (h[c, 1] > 0) & ~before
            cut_c[tri[fc].ravel()] = True
            cut_c &= ~vb
            print(f"  {side:9s} cut vertices {cut_c.sum()}")
        print("  band      | correction^2 share: scored / cut / unreached | cut vertices: truth slope median")
        for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 70)):
            m = (dist >= lo) & (dist < hi)
            tot = c2[m].sum()
            vs = np.zeros(mesh.n_vertices)
            np.add.at(vs, tri.ravel(), np.repeat(slope_t, 3))
            cnt = np.bincount(tri.ravel(), minlength=mesh.n_vertices)
            vslope = vs / np.maximum(cnt, 1)
            print(f"  {lo:2d}-{hi:2d} m  | {c2[m & vb].sum() / tot:6.1%} / {c2[m & vc].sum() / tot:6.1%} / "
                  f"{c2[m & ~vb & ~vc].sum() / tot:6.1%} | {np.median(vslope[m & vc]) if (m & vc).any() else np.nan:5.1f} deg")

    vs = np.zeros(mesh.n_vertices)
    np.add.at(vs, tri.ravel(), np.repeat(slope_t, 3))
    vslope = vs / np.maximum(np.bincount(tri.ravel(), minlength=mesh.n_vertices), 1)
    keep = (dist[tri] < 60).all(axis=1)
    fig, axs = plt.subplots(1, 3, figsize=(24, 8), sharex=True, sharey=True, constrained_layout=True)
    t = Triangulation(x, y, tri)
    t.set_mask(~keep)
    im = axs[0].tripcolor(t, facecolors=slope_t, cmap="magma", vmin=0, vmax=np.percentile(slope_t[keep], 99), rasterized=True)
    fig.colorbar(im, ax=axs[0], label="truth slope (deg)", shrink=0.7)
    axs[0].set_title("truth slope")
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9d9d9", "#4c9be8", "#e8604c"])
    for ax, name in zip(axs[1:], ("truth", "fit")):
        ax.tripcolor(t, facecolors=cls[name].astype(float), cmap=cmap, vmin=-0.5, vmax=2.5, rasterized=True)
        ax.tricontour(t, vslope, levels=[20.0], colors="k", linewidths=0.6)
        ax.set_title(f"bins traced on the {name}\nblue scored, red only beyond the far edge, grey unreached; black: truth slope 20 deg")
    for ax in axs:
        for p in tr:
            ax.plot(p[:, 0] - o[0], p[:, 1] - o[1], color="k", lw=0.3)
        ax.set_aspect("equal")
    fig.suptitle(f"far-edge cut, {args.fit.stem} (red: no intensity term because of --far-edge with --far-extent 0)")
    out = args.out or Path("figs") / f"{args.fit.stem}_far_edge.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
