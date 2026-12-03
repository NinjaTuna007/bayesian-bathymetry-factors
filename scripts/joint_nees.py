#!/usr/bin/env python3
r"""Joint depth NEES of a run against a reference, by distance band, from the run's saved Laplace precision.

Usage: python scripts/joint_nees.py RUN.npz PASSES.npz POINTS.npy|POINTS.npz [--check]

For the scored vertices :math:`S` of a band (reference depth present, under a scored bin) with errors
:math:`e_S = \hat d_S - d^\mathrm{r}_S`, the joint NEES is :math:`e_S^\top \Sigma_{SS}^{-1} e_S`, with
:math:`\Sigma_{SS}` the posterior covariance of those depths, the :math:`SS` block of :math:`H^{-1}`. Its inverse
is the Schur complement of :math:`H` on :math:`S`, so with :math:`C` every other free unknown

.. math::

    e_S^\top \Sigma_{SS}^{-1} e_S = e_S^\top H_{SS} e_S - b^\top H_{CC}^{-1} b \; , \qquad b = H_{CS} e_S \; ,

one sparse Cholesky solve per band. For a consistent map it follows :math:`\chi^2_k`, :math:`k = |S|`: mean
:math:`k`, sd :math:`\sqrt{2k}`. Printed per band: :math:`k`, the joint NEES over :math:`k`
(1 when consistent), the per-vertex (marginal) NEES mean for comparison, and the 95 % bound of the ratio,
:math:`1 + 1.645 \sqrt{2/k}`. The reference's own error is left out.

`--check` draws :math:`e_S` from the posterior itself (`laplace.sample_precision`): the ratio must then be
about 1.
"""
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from run_map import tracks_of
from scipy.spatial import KDTree
from sksparse.cholmod import cho_factor
from twin_eval import BANDS, reference_on_mesh

from bbf.inference.laplace import sample_precision
from bbf.io import load_depths


def joint(H: sp.csr_matrix, S: np.ndarray, e: np.ndarray) -> float:
    """:math:`e^\top (H^{-1})_{SS}^{-1} e` for index set S of H's rows, by the Schur complement."""
    C = np.setdiff1d(np.arange(H.shape[0]), S)  # pyright: ignore[reportOptionalSubscript]  # stub: shape None
    HSS = H[S][:, S]
    b = H[C][:, S] @ e
    f = cho_factor(sp.csc_matrix(H[C][:, C]))
    return float(e @ (HSS @ e) - b @ f.solve(b))


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("passes", type=Path)
    ap.add_argument("points", type=Path)
    ap.add_argument("--check", action="store_true", help="also with errors drawn from the posterior (ratio ~1)")
    args = ap.parse_args()

    mesh, d, ex = load_depths(args.run)
    z = np.load(args.run.with_name(f"{args.run.stem}_H.npz"))
    H = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    free = z["free"]
    H = H[free][:, free]  # depths are the first n rows, all free
    n = mesh.n_vertices
    pts = np.load(args.points)
    pts = pts["xyz"] if isinstance(pts, np.lib.npyio.NpzFile) else pts
    ref = reference_on_mesh(pts, mesh)
    seen = np.load(args.run.with_name(f"{args.run.stem}_seen.npz"))["count"] > 0
    v = mesh.vertices + np.asarray(mesh.origin)
    dist = KDTree(np.concatenate(tracks_of(args.passes))).query(v)[0]
    sd = ex["sd_d"]
    x = sample_precision(H, 1, rng=1)[:n, 0] if args.check else None

    print(f"{args.run.stem}: joint depth NEES against {args.points.name}")
    print(" band     |     k  | joint / k | 95% bound | marginal mean | check (posterior draw) / k")
    for lo, hi in BANDS + ((0, 50),):
        S = np.flatnonzero(np.isfinite(ref) & seen & (dist >= lo) & (dist < hi))
        if len(S) == 0:
            continue
        e = d[S] - ref[S]
        q = joint(H, S, e)
        k = len(S)
        line = (f"{lo:3d}-{hi:2d} m  | {k:6d} | {q / k:9.4g} | {1 + 1.645 * np.sqrt(2 / k):9.4f} | "
                f"{np.mean(e**2 / sd[S]**2):13.4g}")
        if x is not None:
            line += f" | {joint(H, S, x[S]) / k:.3f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
