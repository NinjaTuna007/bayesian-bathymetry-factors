r"""The SPDE/GMRF prior of `bbf.prior` as GTSAM factors.

Ola's prior on the vertex depths is

.. math::

    \beta \sim \mathcal{N}(\mu_\beta, \Sigma_\beta), \qquad
    d \mid \beta \sim \mathcal{N}(X\beta, \Lambda^{-1}), \qquad
    \Lambda = \tau^2 K C^{-1} K \;(\alpha = 2), \quad \tau^2 K C^{-1} K C^{-1} K \;(\alpha = 3),

with :math:`K = \kappa^2 C + S` sparse and :math:`C` diagonal (`bbf.prior.spde`). The SPDE gives a
sparse square root :math:`\Lambda = R^\top R` without a factorization:

* :math:`\alpha = 2`: :math:`R = \tau C^{-1/2} K`, one row per vertex on the vertex and its six
  neighbors;
* :math:`\alpha = 3`: with :math:`B = C^{-1/2} K` and
  :math:`C^{-1/2} K C^{-1/2} = \sum_e D_e K_e D_e` over triangles (:math:`K_e` the element matrix,
  :math:`D_e` the global :math:`C^{-1/2}` at its vertices), each triangle gives three rows
  :math:`\tau U_e B_e` with :math:`U_e^\top U_e = D_e K_e D_e`.

Each group of rows becomes one linear `gtsam.CustomFactor` on the depth keys its rows touch and,
with a trend, the trend key: residual :math:`R_g (d - X\beta)`, unit noise. The sum of their
errors is :math:`\tfrac12 (d - X\beta)^\top \Lambda (d - X\beta)`, and their linearization has
Hessian :math:`\Lambda` exactly. The trend's own prior is a `PriorFactorVector`. See
`docs/GTSAM-PORT.md` for why this split and not one factor with :math:`\Lambda = L L^\top`.

With Ola's slope factor (`Prior.slope`), each face :math:`f` adds a `SlopeFactor` on its three depths
(and the trend): two rows :math:`\sqrt{w_f}\, G_f`, :math:`G_f` the face's gradient operator, with
residual :math:`\sqrt{w_f}\, G_f (u - m)`, :math:`u = d - X\beta` and :math:`m` Ola's `Prior.slope_mean` (the
coarse surface the Student-t factor measures from; 0 without it or for the Gaussian). Gaussian (`slope_nu` None):
:math:`w_f = 1/s^2`, a linear factor with error equal to its :math:`-\log p`. Student-t: :math:`w_f`
is taken at the point the factor is evaluated at and held fixed in its Jacobian, so the
linearization is Ola's reweighted curvature `Prior.at(d, beta)` and :math:`-A^\top r` his exact
gradient; :math:`\tfrac12\lVert r \rVert^2` is then not :math:`-\log p`, and the line search stays on
`objective.value`.
"""
import math
from collections.abc import Callable

import gtsam
import numpy as np
import scipy.sparse as sp

from bbf.mesh import Mesh
from bbf.prior.spde import Prior, mass, operator, slope_weight, stiffness, tau2
from bbf_gtsam.keys import B, D

EDGE_RTOL = 1e-9  # relative: Ola's lattice is equilateral to rounding; anything more is another mesh


def kappa2(mesh: Mesh, rho: float, alpha: int) -> float:
    r""":math:`\kappa^2` of Ola's `operator`, read off it (:math:`K - S = \kappa^2 C`), not a second formula."""
    K, S, C = operator(mesh, rho, alpha), stiffness(mesh), mass(mesh).diagonal()
    return float((K - S).diagonal()[0] / C[0])


def element_operator(mesh: Mesh, rho: float, alpha: int = 2) -> np.ndarray:
    r"""(m, 3, 3) element matrices :math:`K_e = \kappa^2 C_e + S_e`, lumped :math:`C_e = \tfrac{|e|}{3} I`; they sum to `operator`.

    Ola's `mass` and `stiffness` are the closed forms of his equilateral lattice of side h; these
    element matrices sum to them only there, so any other mesh raises.
    """
    p = mesh.vertices[mesh.triangles]  # (m, 3, 2)
    edges = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2)
    if np.abs(edges - mesh.h).max() > EDGE_RTOL * mesh.h:
        raise ValueError("element_operator needs Ola's equilateral lattice (every edge of length h)")
    E = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], axis=2)  # (m, 2, 2), columns are edges
    area = 0.5 * np.abs(np.linalg.det(E))
    G = np.linalg.inv(E).transpose(0, 2, 1) @ np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])  # (m, 2, 3) hat gradients
    S_e = area[:, None, None] * G.transpose(0, 2, 1) @ G
    return S_e + kappa2(mesh, rho, alpha) * (area / 3)[:, None, None] * np.eye(3)


def spde_sqrt(mesh: Mesh, rho: float, sigma: float, alpha: int = 2) -> tuple[sp.csr_matrix, list[np.ndarray]]:
    r"""Sparse :math:`R` with :math:`R^\top R = \Lambda(\rho, \sigma)` of `bbf.prior.spde.precision`, and its row groups.

    Groups are the rows that go into one factor: one row per vertex for :math:`\alpha = 2`, three
    per triangle for :math:`\alpha = 3`.
    """
    if alpha not in (2, 3):
        raise ValueError("alpha must be 2 or 3")
    tau = math.sqrt(tau2(rho, sigma, alpha))
    c_isqrt = 1.0 / np.sqrt(mass(mesh).diagonal())
    Bm = sp.csr_matrix(sp.diags(c_isqrt) @ operator(mesh, rho, alpha))  # C^{-1/2} K
    if alpha == 2:
        return sp.csr_matrix(tau * Bm), [np.array([i]) for i in range(mesh.n_vertices)]
    tri = mesh.triangles
    Ke = element_operator(mesh, rho, alpha)
    De = c_isqrt[tri]  # (m, 3)
    Me = De[:, :, None] * Ke * De[:, None, :]
    U = np.linalg.cholesky(Me).transpose(0, 2, 1)  # upper, U^T U = M_e
    rows = []
    for e in range(len(tri)):
        rows.append(sp.csr_matrix(U[e]) @ Bm[tri[e]])
    Rm = sp.csr_matrix(tau * sp.vstack(rows))
    return Rm, [np.arange(3 * e, 3 * e + 3) for e in range(len(tri))]


def _linear_factor(keys: list[int], blocks: list[np.ndarray], offset: np.ndarray | None = None) -> gtsam.CustomFactor:
    """CustomFactor with the linear residual sum_k A_k x_k - offset and unit noise."""
    m = blocks[0].shape[0]

    def error(this: gtsam.CustomFactor, values: gtsam.Values, H: list[np.ndarray] | None) -> np.ndarray:
        r = np.zeros(m) if offset is None else -np.asarray(offset, float)
        for k, A in zip(keys, blocks):
            r += A @ values.atVector(k)
        if H is not None:
            for i, A in enumerate(blocks):
                H[i] = A
        return r

    return gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(m), gtsam.KeyVector(keys), error)


def spde_factors(Rm: sp.csr_matrix,
                 groups: list[np.ndarray],
                 key: Callable[[int], int] = D,
                 X: np.ndarray | None = None,
                 beta_key: int | None = None,
                 mean: np.ndarray | None = None) -> list[gtsam.CustomFactor]:
    r"""One linear factor per row group: residual :math:`R_g (x - X\beta - \mu)`, or :math:`R_g (x - \mu)` without a trend.

    key(i): the key of vertex i's depth; X (n, p) and beta_key: the trend; mean (n,): a known prior mean :math:`\mu`
    (default zero).
    """
    out = []
    for g in groups:
        Rg = Rm[g]
        cols = np.unique(Rg.indices)
        A = Rg[:, cols].toarray()  # (rows, k)
        keys = [key(int(j)) for j in cols]
        blocks = [A[:, [c]] for c in range(len(cols))]
        if beta_key is not None:
            if X is None:
                raise ValueError("a trend key needs its design X")
            keys.append(beta_key)
            blocks.append(-A @ X[cols])
        out.append(_linear_factor(keys, blocks, None if mean is None else Rg @ np.asarray(mean, float)))
    return out


class SlopeFactor:
    r"""Builds the CustomFactor of Ola's slope prior on one face: rows :math:`\sqrt{w_f} G_f` on its depths and the trend.

    face_mask: the face's entry of Ola's `Prior.face_mask` (1 on, 0 off), which multiplies its weight as it does his.
    The gradient is that of :math:`u - m` on the face, :math:`m` Ola's `Prior.slope_mean` (held, so it moves the
    residual and not the rows); the Gaussian factor (`slope_nu` None) takes no mean, as Ola's.
    """

    def __init__(self,
                 prior: Prior,
                 face: int,
                 key: Callable[[int], int] = D,
                 beta_key: int = B(0),
                 face_mask: float = 1.0) -> None:
        if prior.slope is None:
            raise ValueError("the prior has no slope factor (Prior.slope is None)")
        Gx, Gy = prior.grad_rows  # Ola's face gradient operators, (m, n) each
        self.face_mask = face_mask
        self.slope, self.nu = float(prior.slope), prior.slope_nu
        self.verts = np.asarray(prior.mesh.triangles[face])
        self.G = np.vstack([Gx[face, self.verts].toarray(), Gy[face, self.verts].toarray()])  # (2, 3)
        self.X = prior.X[self.verts]  # (3, p)
        held = prior.slope_mean is not None and prior.slope_nu is not None  # Ola's Gaussian factor ignores it
        self.mean = np.asarray(prior.slope_mean, float)[self.verts] if held else np.zeros(3)
        self.keys = [key(int(v)) for v in self.verts] + [beta_key]

    def weight(self, grad_u: np.ndarray) -> float:
        """:math:`w_f`: :math:`1/s^2` for the Gaussian factor, Ola's IRLS weight at this gradient for the Student-t; times `face_mask`."""
        if self.nu is None:
            return self.face_mask / self.slope**2
        return self.face_mask * float(slope_weight(grad_u @ grad_u, self.nu, self.slope))

    def error(self, this: gtsam.CustomFactor, values: gtsam.Values, H: list[np.ndarray] | None) -> np.ndarray:
        d = np.array([values.atVector(k)[0] for k in self.keys[:3]])
        beta = values.atVector(self.keys[3])
        grad_u = self.G @ (d - self.X @ beta - self.mean)
        sw = np.sqrt(self.weight(grad_u))
        if H is not None:  # w held fixed: the IRLS curvature of `Prior.at`, not the Student-t's own Hessian
            for i in range(3):
                H[i] = sw * self.G[:, [i]]
            H[3] = -sw * self.G @ self.X
        return sw * grad_u

    def factor(self) -> gtsam.CustomFactor:
        return gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(2), gtsam.KeyVector(self.keys), self.error)


def prior_graph(prior: Prior, key: Callable[[int], int] = D, beta_key: int = B(0)) -> gtsam.NonlinearFactorGraph:
    r"""Factors of :math:`\log p(\beta) + \log p(d \mid \beta)` for Ola's `Prior`, with its slope factor if it has one."""
    Rm, groups = spde_sqrt(prior.mesh, prior.rho, prior.sigma, prior.alpha)
    g = gtsam.NonlinearFactorGraph()
    for f in spde_factors(Rm, groups, key, prior.X, beta_key):
        g.add(f)
    if prior.slope is not None:
        # Ola's face mask weights the factor per face (`slope_faces`); a face of weight 0 gets no factor
        mask = prior.face_mask()
        for face in np.flatnonzero(mask):
            g.add(SlopeFactor(prior, int(face), key, beta_key, float(mask[face])).factor())
    cov = np.atleast_2d(prior.Sigma_beta).astype(float)
    g.add(gtsam.PriorFactorVector(beta_key,
                                  np.atleast_1d(prior.mu_beta).astype(float),
                                  gtsam.noiseModel.Gaussian.Covariance(cov)))
    return g


def insert_per_vertex(values: gtsam.Values, x: np.ndarray, key: Callable[[int], int] = D) -> gtsam.Values:
    """Insert one Vector1 per vertex."""
    for i, v in enumerate(np.asarray(x, dtype=float)):
        values.insert(key(i), np.array([v]))
    return values
