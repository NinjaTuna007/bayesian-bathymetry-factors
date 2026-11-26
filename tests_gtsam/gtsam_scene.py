"""Shared synthetic scenes of the GTSAM tests: Ola's two-pass problem (tests/test_inference_objective.py) and its pieces.

A plain module, not conftest: `from conftest import` would pick Ola's tests/conftest.py when both
test folders run in one pytest.
"""
from collections.abc import Callable
from dataclasses import dataclass

import gtsam
import jax.numpy as jnp
import numpy as np

from bbf import mesh as M
from bbf import ping as P
from bbf.ping import first_return

DEPTH, SONAR_Z = 20.0, -5.0  # seabed depth (m) and sonar height (m, z up) of the scenes
N_BINS, DR = 400, 0.1  # range bins per side and their width (m)

Ordering = Callable[..., gtsam.Ordering]  # the `ordering` fixture: (n, field, beta_key, u_keys) -> key ordering in Ola's layout


def straight_pass(x0: float, n: int = 4) -> np.ndarray:
    """(n, 6) level poses along y at x = x0, from y = -3 to 3."""
    y = np.linspace(-3, 3, n)
    return np.column_stack([np.full(n, x0), y, np.full(n, SONAR_Z), np.zeros(n), np.zeros(n), np.zeros(n)])


def level(x0: float, y0: float = 0.0) -> np.ndarray:
    """(6,) a level pose at (x0, y0)."""
    return np.array([x0, y0, SONAR_Z, 0.0, 0.0, 0.0])


@dataclass(frozen=True)
class TwoPassScene:
    """Two passes over a bump: mesh, true depths, theta, curve samples u, per pass poses, intensities y, labels, first echoes r0; and a start d0."""
    mesh: M.Mesh
    d_true: np.ndarray
    theta: P.Theta
    u: np.ndarray
    poses: list[np.ndarray]
    y: list[np.ndarray]
    labels: list[np.ndarray]
    r0: list[np.ndarray]
    d0: np.ndarray


def two_pass_scene(seed: int = 0) -> TwoPassScene:
    """Ola's two-pass synthetic problem, four level pings a pass, with first echoes from the true seabed (5 cm noise)."""
    m = M.build(-30.0, 30.0, -8.0, 8.0, h=1.0, origin=(0.0, 0.0))
    v = m.vertices
    d_true = DEPTH - 3.0 * np.exp(-((v[:, 0] - 2) ** 2 + v[:, 1] ** 2) / (2 * 4.0**2))
    th = P.Theta(noise=1e-7, L=0.6, eps=0.02, eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0, log_kappa_std=1.0)
    u = P.u_grid(N_BINS, DR, du=0.05)
    rng = np.random.default_rng(seed)
    poses, ys, labels = [], [], []
    for x0 in (-6.0, 6.0):
        pp = straight_pass(x0)
        S = np.asarray(P.unit_intensities(m, jnp.asarray(d_true), pp, th, u, N_BINS, DR))
        y = rng.gamma(th.L, (S + 1e-7) / th.L)
        poses.append(pp)
        ys.append(y)
        labels.append(np.stack([[P.block_labels(y[t, c], th, c, DR) for c in (0, 1)] for t in range(len(pp))]))
    u_fr = jnp.asarray(first_return.FirstReturn([np.ones((1, 2))]).u)
    r0 = [np.array([[float(first_return.nearest(m, jnp.asarray(d_true), jnp.asarray(x), c, u_fr, first_return.TAU)[0])
                     for c in (0, 1)] for x in pp]) + 0.05 * rng.standard_normal((len(pp), 2)) for pp in poses]
    return TwoPassScene(m, d_true, th, u, poses, ys, labels, r0, d_true + 0.3 * np.sin(v[:, 0] / 5))
