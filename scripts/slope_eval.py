#!/usr/bin/env python3
r"""Score the seabed slopes of runs against planes fitted to the 3DSS points, with their consistency.

Usage: python scripts/slope_eval.py REFERENCE.npz PASSES.npz RUN.npz [RUN.npz ...] [--windows 1 5 10] [--samples 300]

REFERENCE.npz is written by `scripts/reference_3dss.py` (world points ``xyz`` with ``pass``), evaluation only.
The plane is tiled into windows of whole mesh triangles: equilateral triangles of side :math:`W` on the mesh
lattice (`triangle_windows`). In each window a plane
:math:`d = a + g^\top (q - \bar q)` is fitted by least squares to the 3DSS depths
:math:`d_p = z_\mathrm{ref} - z_p` (two passes: points further than `TRIM` robust sds from the first plane are
dropped). A window is kept with at least `MIN_POINTS` points whose positions spread over at least
`MIN_SPREAD` :math:`W` along both principal axes. The reference gradient is
:math:`g = \sum_p w_p d_p` with :math:`w_p = S^{-1}(q_p - \bar q)`, :math:`S = \sum_p (q_p - \bar q)(q_p - \bar q)^\top`,
and its covariance :math:`R = \hat\sigma^2 S^{-1}` from the residual variance :math:`\hat\sigma^2`.

The run's gradient in a window is the mean of the constant gradients of its mesh faces that hold reference
points, :math:`g_\mathrm{fit} = G\,d`, linear in the vertex depths; so its posterior covariance is :math:`\Sigma = G H^{-1} G^\top`, estimated from samples of
:math:`\mathcal N(0, H^{-1})` with the run's saved Laplace precision ``<stem>_H.npz`` (``infer.py --save-precision``).

Per window size and band of distance to the nearest track, on seen windows (at least half the points over
the run's seen vertices, ``<stem>_seen.npz``):
- the median slope :math:`\arctan\lVert g \rVert` of the reference, the start and the fit;
- the median angle between the fit's and the reference's normals :math:`(g, 1)`;
- the recovered fraction across and along the nearest track: :math:`\sum g_\mathrm{fit} g / \sum g^2` of each
  component (1: the slopes are recovered, 0: flat);
- the slope NEES :math:`e^\top (\Sigma + R)^{-1} e`, :math:`e = g_\mathrm{fit} - g`, :math:`\chi^2_2` when consistent
  (mean 2, median 1.39, 95 % below 5.99): its median and the share below 5.99; and the across-track component
  alone (:math:`\chi^2_1`: median 0.45, 95 % below 3.84).

The 3DSS's own consistency: in windows two passes cover, each fitted from its own points, the angle between the
two passes' normals and the pair NEES :math:`(g_a - g_b)^\top (R_a + R_b)^{-1} (g_a - g_b)`.
The residuals within a window are not independent (passes disagree, the seabed is not a plane over :math:`W`), so
:math:`R` from the residuals is too small: it is scaled by the factor that brings the median pair NEES to the
:math:`\chi^2_2` median, and the scaled :math:`R` enters the run's slope NEES.
"""
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from run_map import tracks_of
from scipy.spatial import KDTree
from sksparse.cholmod import cho_factor

from bbf import mesh as M
from bbf.inference.laplace import sample_precision
from bbf.io import load_depths
from bbf.mesh.lattice import ROW

BANDS = ((0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50))
MIN_POINTS, MIN_SPREAD, TRIM = 12, 0.1, 3.0  # spread: sd along the narrow axis over W (triangle windows)
CHI2_2, CHI2_1, CHI2_2_MEDIAN = 5.991, 3.841, 1.386


def window_fit(q: np.ndarray, d: np.ndarray, key: np.ndarray, W: float):
    """Least-squares planes per window key (sorted unique keys), from local points q (m, 2) and depths d (m,).

    Returns (keys, mean position (k, 2), gradient (k, 2), S^-1 (k, 2, 2), residual variance (k,), count (k,),
    weights w (m, 2) of every point (zero for dropped points and windows), window index (m,) of every point).
    """
    keys, idx = np.unique(key, return_inverse=True)
    k = len(keys)
    use = np.ones(len(q), bool)
    for _ in range(2):
        n = np.bincount(idx, use, minlength=k).astype(float)
        mq = np.column_stack([np.bincount(idx, q[:, j] * use, minlength=k) for j in (0, 1)]) / np.maximum(n, 1)[:, None]
        md = np.bincount(idx, d * use, minlength=k) / np.maximum(n, 1)
        x = q - mq[idx]
        z = d - md[idx]
        S = np.stack([[np.bincount(idx, x[:, a] * x[:, b] * use, minlength=k) for b in (0, 1)] for a in (0, 1)], -1)
        S = np.moveaxis(S, 0, 1)  # (k, 2, 2)
        b = np.column_stack([np.bincount(idx, x[:, j] * z * use, minlength=k) for j in (0, 1)])
        ev = np.linalg.eigvalsh(S) / np.maximum(n, 1)[:, None]
        ok = (n >= MIN_POINTS) & (np.sqrt(np.maximum(ev[:, 0], 0)) >= MIN_SPREAD * W)
        Si = np.full_like(S, np.nan)
        Si[ok] = np.linalg.inv(S[ok])
        g = np.einsum("kab,kb->ka", Si, b)
        r = z - np.einsum("ma,ma->m", x, g[idx])
        s2 = np.bincount(idx, r**2 * use, minlength=k) / np.maximum(n - 3, 1)
        use = use & ok[idx] & (np.abs(r) <= TRIM * np.sqrt(s2[idx]) + 1e-3)
    w = np.where(use[:, None], np.einsum("mab,mb->ma", Si[idx], x), 0.0)  # pyright: ignore[reportPossiblyUnbound]  # the loop runs twice
    return keys, mq, g, Si, s2, n, ok, np.nan_to_num(w), idx  # pyright: ignore[reportPossiblyUnbound]


def triangle_windows(mesh, q: np.ndarray, W: float) -> np.ndarray:
    r"""Window key (m,) of local points q: the equilateral triangle of side `W` (a multiple of the mesh side) on the
    mesh lattice that holds the mesh triangle under the point; such a window is a union of whole mesh triangles.
    Points off the mesh get -1. Keys are non-negative otherwise, so key * 16 + pass is unique."""
    m = round(W / mesh.h)
    tri, _, inside = (np.asarray(a) for a in M.locate(mesh, q))
    c = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)[tri]].mean(axis=1)  # centroid of the mesh triangle
    b = (c[:, 1] - mesh.y0) / (ROW * mesh.h)  # skew lattice coordinates, as in `bbf.mesh.locate`
    a = (c[:, 0] - mesh.x0) / mesh.h - b / 2
    A, B = a / m, b / m
    i, j = np.floor(A).astype(np.int64), np.floor(B).astype(np.int64)
    up = ((A - i) + (B - j) >= 1).astype(np.int64)
    i, j = i - i[inside].min(), j - j[inside].min()
    return np.where(inside, (i * 1_000_003 + j) * 2 + up, -1)


def face_mean_operator(mesh, q: np.ndarray, idx: np.ndarray, k: int) -> sp.csr_matrix:
    r"""G (2k, n): mean gradient :math:`\nabla d(\triangle)` of the mesh faces that hold reference points, per window;
    row 2i + j is component j of window i. The face gradient is constant per face and linear in its three depths."""
    tri, _, inside = (np.asarray(a) for a in M.locate(mesh, q))
    pair = np.unique(np.stack([idx[inside], tri[inside]], axis=1), axis=0)  # (window, face), each face once
    win, face = pair[:, 0], pair[:, 1]
    count = np.bincount(win, minlength=k).astype(float)
    ops = np.asarray(mesh._grad_ops)[face]  # gradient = ops[:, :, 0] (d1 - d0) + ops[:, :, 1] (d2 - d0)
    vert = np.asarray(mesh.triangles)[face]
    coef = {0: -(ops[:, :, 0] + ops[:, :, 1]), 1: ops[:, :, 0], 2: ops[:, :, 1]}
    rows, cols, vals = [], [], []
    for j in (0, 1):
        for c in range(3):
            rows.append(2 * win + j)
            cols.append(vert[:, c])
            vals.append(coef[c][:, j] / count[win])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * k, mesh.n_vertices))


def gradient_operator(mesh, q: np.ndarray, w: np.ndarray, idx: np.ndarray, k: int) -> sp.csr_matrix:
    """G (2k, n): window gradients of the plane fits to the mesh depth at the points; row 2i + j is component j of window i."""
    tri, bary, inside = (np.asarray(a) for a in M.locate(mesh, q))
    vert = np.asarray(mesh.triangles)[tri]  # (m, 3)
    rows, cols, vals = [], [], []
    for j in (0, 1):
        for c in range(3):
            v = w[:, j] * bary[:, c] * inside
            nz = v != 0
            rows.append(2 * idx[nz] + j)
            cols.append(vert[nz, c])
            vals.append(v[nz])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * k, mesh.n_vertices))


def slope_deg(g):
    return np.degrees(np.arctan(np.linalg.norm(g, axis=-1)))


def normal_angle(ga, gb):
    na = np.concatenate([ga, np.ones(ga.shape[:-1] + (1,))], -1)
    nb = np.concatenate([gb, np.ones(gb.shape[:-1] + (1,))], -1)
    c = np.sum(na * nb, -1) / np.linalg.norm(na, axis=-1) / np.linalg.norm(nb, axis=-1)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def nees(e, C):
    """:math:`e^\top C^{-1} e` per row; NaN where C is not positive definite."""
    det = C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] ** 2
    out = (C[:, 1, 1] * e[:, 0] ** 2 - 2 * C[:, 0, 1] * e[:, 0] * e[:, 1] + C[:, 0, 0] * e[:, 1] ** 2) / det
    return np.where(det > 0, out, np.nan)


def track_frame(tracks: list[np.ndarray], at: np.ndarray):
    """Distance (k,) to the nearest track point and the unit along-track direction (k, 2) there."""
    pts = np.concatenate(tracks)
    dirs = np.concatenate([np.gradient(t, axis=0) for t in tracks])
    norm = np.linalg.norm(dirs, axis=1)
    moving = norm > 1e-3  # a stationary ping has no direction: take the direction of the nearest moving one
    dirs = dirs[moving] / norm[moving, None]
    dist = KDTree(pts).query(at)[0]
    return dist, dirs[KDTree(pts[moving]).query(at)[1]]


def posterior_cov(path: Path, G: sp.csr_matrix, n: int, samples: int, rng=0) -> np.ndarray | None:
    """(k, 2, 2) covariance of G d under the run's Laplace posterior, or None without `<stem>_H.npz`."""
    f = path.with_name(f"{path.stem}_H.npz")
    if not f.exists():
        return None
    z = np.load(f)
    H = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    free = z["free"]
    X = np.zeros((H.shape[0], samples))
    X[free] = sample_precision(H[free][:, free], samples, rng)
    Y = (G @ X[:n]).reshape(-1, 2, samples)
    return np.einsum("kas,kbs->kab", Y, Y) / samples


_FACTORS: dict = {}


def joint_across(path: Path, B: sp.csr_matrix, e: np.ndarray, r: np.ndarray, n: int, chunk: int = 256) -> float | None:
    r"""Joint NEES :math:`e^\top (B H^{-1} B^\top + \mathrm{diag}\, r)^{-1} e` of the across-track slope errors e (k,)
    of k windows, B (k, n) the across-track gradient operator on the depths, r (k,) the reference variances;
    None without the run's `<stem>_H.npz`. :math:`B H^{-1} B^\top` is built column block by column block from
    sparse Cholesky solves."""
    f = path.with_name(f"{path.stem}_H.npz")
    if not f.exists():
        return None
    if f not in _FACTORS:  # one factorization per run
        z = np.load(f)
        H = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        H = H[z["free"]][:, z["free"]]
        _FACTORS[f] = (cho_factor(sp.csc_matrix(H)), H.shape[0])
    F, N = _FACTORS[f]
    Bp = sp.hstack([B, sp.csr_matrix((B.shape[0], N - n))]).tocsr()  # depths are the first n unknowns
    k = B.shape[0]
    S = np.empty((k, k))
    for i in range(0, k, chunk):
        X = F.solve(Bp[i:i + chunk].T.toarray())
        S[:, i:i + chunk] = Bp @ X
    S = 0.5 * (S + S.T) + np.diag(r)
    return float(e @ np.linalg.solve(S, e))


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("reference", type=Path)
    ap.add_argument("passes", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--windows", type=float, nargs="+", default=[1.0, 5.0, 10.0],
                    help="window sides (m), multiples of the mesh side")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--max-dist", type=float, default=50.0)
    ap.add_argument("--all-only", action="store_true", help="only the row over all distances, not the bands")
    ap.add_argument("--joint", action="store_true", help="also the joint across-track slope NEES per band (sparse solves)")
    args = ap.parse_args()

    ref = np.load(args.reference)
    xyz, pas = ref["xyz"], ref["pass"]
    tracks = tracks_of(args.passes)
    mesh, _, _ = load_depths(args.runs[0])
    q = np.asarray(mesh.to_local(xyz[:, :2]))
    dref = mesh.z_ref - xyz[:, 2]
    near = KDTree(np.concatenate(tracks)).query(xyz[:, :2], distance_upper_bound=args.max_dist + 10)[0] < np.inf
    q, dref, pas = q[near], dref[near], pas[near]
    print(f"{args.reference}: {near.sum()} points within {args.max_dist + 10:g} m of the tracks")

    for W in args.windows:
        key = triangle_windows(mesh, q, W)
        on = key >= 0
        q, dref, pas, key = q[on], dref[on], pas[on], key[on]
        keys, mq, g, Si, s2, n, ok, _, idx = window_fit(q, dref, key, W)
        R = s2[:, None, None] * Si
        G = face_mean_operator(mesh, q, idx, len(keys))
        at = mq + np.asarray(mesh.origin)
        dist, along = track_frame(tracks, at)
        across = np.column_stack([-along[:, 1], along[:, 0]])
        print(f"\n=== windows {W:g} m: {ok.sum()} of {len(keys)} kept; points per window median {np.median(n[ok]):.0f}, "
              f"residual sd median {np.sqrt(np.median(s2[ok])):.3f} m, reference gradient sd median "
              f"{np.sqrt(np.nanmedian(R[ok, 0, 0] + R[ok, 1, 1])):.4f}")

        # the 3DSS's own consistency between passes
        pk = key * 16 + pas
        kp, _, gp, Sip, s2p, _, okp, _, _ = window_fit(q, dref, pk, W)
        win = kp // 16
        rows = []
        for a in range(int(pas.max()) + 1):
            for b in range(a + 1, int(pas.max()) + 1):
                sa = np.flatnonzero((kp % 16 == a) & okp)
                sb = np.flatnonzero((kp % 16 == b) & okp)
                _, ja, jb = np.intersect1d(win[sa], win[sb], assume_unique=True, return_indices=True)
                if len(ja) == 0:
                    continue
                ca, cb = sa[ja], sb[jb]
                Rp = s2p[ca, None, None] * Sip[ca] + s2p[cb, None, None] * Sip[cb]
                rows.append((normal_angle(gp[ca], gp[cb]), nees(gp[ca] - gp[cb], Rp)))
        if rows:
            ang = np.concatenate([r[0] for r in rows])
            ne = np.concatenate([r[1] for r in rows])
            inflate = max(float(np.nanmedian(ne)) / CHI2_2_MEDIAN, 1.0)
            R = inflate * R
            print(f"3DSS pass pairs: {len(ang)} windows; normal angle med / q90 {np.median(ang):.2f} / "
                  f"{np.quantile(ang, 0.9):.2f} deg; pair NEES median {np.nanmedian(ne):.3g}, "
                  f"share < 5.99 {np.nanmean(ne < CHI2_2):.0%}; reference covariance inflated by {inflate:.3g} "
                  f"(gradient sd median now {np.sqrt(np.nanmedian(R[ok, 0, 0] + R[ok, 1, 1])):.4f})")

        for path in args.runs:
            _, d, _ = load_depths(path)
            _, d0, _ = load_depths(path.with_name(f"{path.stem}_start.npz"))
            gf = (G @ d).reshape(-1, 2)
            g0 = (G @ d0).reshape(-1, 2)
            seen_f = path.with_name(f"{path.stem}_seen.npz")
            if seen_f.exists():
                seen_v = np.load(seen_f)["count"] > 0
                tri, _, inside = (np.asarray(a) for a in M.locate(mesh, q))
                pt_seen = seen_v[np.asarray(mesh.triangles)[tri]].all(axis=1) & inside
                seen = np.bincount(idx, pt_seen, minlength=len(keys)) / np.maximum(np.bincount(idx, minlength=len(keys)), 1) >= 0.5
            else:
                seen = np.ones(len(keys), bool)
            C = posterior_cov(path, G, mesh.n_vertices, args.samples)
            print(f"\n{path.stem} (seen from {'its own mask' if seen_f.exists() else 'nothing: all windows'}; "
                  f"{'with' if C is not None else 'no'} Laplace covariance)")
            print(" band     |    n  | slope med: ref / start / fit (deg) | normal err med: start, fit | "
                  "recovered across / along | NEES med, <5.99 | across NEES med, <3.84 | fit sd med (deg) | "
                  "across error rms +- sd rms (deg)")
            for lo, hi in ((0, args.max_dist),) if args.all_only else BANDS + ((0, args.max_dist),):
                m = ok & seen & (dist >= lo) & (dist < hi)
                if not m.any():
                    continue
                gr, ga, gs = g[m], gf[m], g0[m]
                ac, al = across[m], along[m]
                # least squares of the fit's component on the reference's, the reference's own noise taken out of the
                # denominator (otherwise noise in the reference reads as "slopes not recovered")
                rec = [np.sum(np.sum(ga * u, 1) * np.sum(gr * u, 1))
                       / max(np.sum(np.sum(gr * u, 1) ** 2 - np.einsum("ka,kab,kb->k", u, R[m], u)), 1e-12) for u in (ac, al)]
                line = (f"{lo:3.0f}-{hi:2.0f} m  | {m.sum():5d} | {np.median(slope_deg(gr)):5.1f} / {np.median(slope_deg(gs)):5.1f} / "
                        f"{np.median(slope_deg(ga)):5.1f}        | {np.median(normal_angle(gs, gr)):5.1f}, "
                        f"{np.median(normal_angle(ga, gr)):5.1f}       | {rec[0]:5.2f} / {rec[1]:5.2f}           |")
                if C is not None:
                    Ct = C[m] + R[m]
                    e = ga - gr
                    ne = nees(e, Ct)
                    ea = np.sum(e * ac, 1)
                    va = np.einsum("ka,kab,kb->k", ac, Ct, ac)
                    na = np.where(va > 0, ea**2 / np.where(va > 0, va, 1.0), np.nan)
                    sd = np.degrees(np.sqrt(np.einsum("ka,kab,kb->k", ac, C[m], ac)))
                    rms_e = np.degrees(np.arctan(np.sqrt(np.mean(ea**2))))  # across-track gradient error, rms
                    rms_s = np.degrees(np.arctan(np.sqrt(np.mean(np.einsum("ka,kab,kb->k", ac, C[m], ac)))))
                    line += (f" {np.nanmedian(ne):8.3g}, {np.nanmean(ne < CHI2_2):4.0%} | {np.nanmedian(na):8.3g}, "
                             f"{np.nanmean(na < CHI2_1):4.0%}  | {np.median(sd):.2f} | {rms_e:5.1f} +- {rms_s:4.2f} | "
                             f"across NEES mean {np.nanmean(na):.3g}")
                    if args.joint:
                        W_ = np.flatnonzero(m)
                        rows = sp.vstack([sp.csr_matrix(ac[j]) @ G[2 * w:2 * w + 2] for j, w in enumerate(W_)]).tocsr()
                        rv = np.einsum("ka,kab,kb->k", ac, R[m], ac)
                        nj = joint_across(path, rows, ea, rv, mesh.n_vertices)  # pyright: ignore[reportArgumentType]  # stub: tocsr may give an array
                        assert nj is not None  # C, hence the run's <stem>_H.npz, exists
                        line += f" | joint across NEES / k {nj / len(W_):.4g} (95% bound {1 + 1.645 * np.sqrt(2 / len(W_)):.3f})"
                print(line)


if __name__ == "__main__":
    main()
