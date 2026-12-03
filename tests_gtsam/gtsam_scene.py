"""Shared synthetic scenes of the GTSAM tests: Ola's two-pass problem (tests/test_inference_objective.py) and its pieces.

A plain module, not conftest: `from conftest import` would pick Ola's tests/conftest.py when both
test folders run in one pytest.
"""
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import gtsam
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bbf import mesh as M
from bbf import ping as P
from bbf import prior as PR
from bbf.inference import objective as O
from bbf.inference.gauss_newton import coarse_basis
from bbf.inference.loop import ratio_from_render, scored_faces, with_ratio
from bbf.match.ratio import RatioMatch
from bbf.ping import first_return, horizon

DEPTH, SONAR_Z = 20.0, -5.0  # seabed depth (m) and sonar height (m, z up) of the scenes
N_BINS, DR = 400, 0.1  # range bins per side and their width (m)

Ordering = Callable[..., gtsam.Ordering]  # the `ordering` fixture: (n, beta_key, u_keys) -> key ordering in Ola's layout

# twin3slopec's settings (scripts/infer.py): Student-t slope factor, model error on the ping factor and the
# ratio match, roughness, ring cells with at least 3 bins a visit, reassigned every step, a coarse 8 m step
SLOPE, SLOPE_NU, SLOPE_COARSE = 0.4, 1.0, 8.0
PING_MODEL_SD, ROUGHNESS = 0.5, 0.1
SLOPEC_RATIO = RatioMatch(model_sd=0.5, cells="ring", per_step=True, min_bins=3)
COARSE = (8.0, 4.0)  # a ladder of coarse spacings (m), as `--coarse` takes them, fitting the 60 x 16 m scene
TEMPER = 0.3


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


def ping_times(scene: TwoPassScene) -> list[np.ndarray]:
    """Per pass (n,): ping times 0.1 s apart, the passes 100 s apart (so each pass is its own visit)."""
    return [np.arange(len(p)) * 0.1 + 100.0 * i for i, p in enumerate(scene.poses)]


def quiet(_: str) -> None:
    """A log that drops every line."""


def slope_mean(prior: PR.Prior, d: np.ndarray, beta: np.ndarray, spacing: float) -> np.ndarray:
    """The coarse surface `bbf.inference.loop.infer` fits to the depths (less the trend) at a round's start (`slope_coarse`)."""
    Pc = coarse_basis(prior.mesh, spacing)
    uc = np.asarray(d, float) - prior.X @ np.asarray(beta, float)
    c = spla.spsolve(sp.csc_matrix(Pc.T @ Pc + 1e-6 * sp.identity(Pc.get_shape()[1])), Pc.T @ uc)
    return np.asarray(Pc @ c)


def slopec_problem(scene: TwoPassScene, ratio: bool = True) -> O.Problem:
    """The two-pass scene with twin3slopec's model, set up at the start d0 as one round of `loop.infer` sets it up:
    the slope factor on the scored faces about the coarse surface, the first-return and horizon factors and, with
    `ratio`, the ring cells."""
    sc = scene
    beta = np.array([DEPTH])
    th = dataclasses.replace(sc.theta, model_sd=PING_MODEL_SD, roughness=ROUGHNESS)
    prior = PR.Prior(sc.mesh, 5.0, 2.0, mu_beta=beta, Sigma_beta=np.array([[25.0]]), slope=SLOPE, slope_nu=SLOPE_NU)
    blocks = horizon.scored_blocks(sc.labels, None, None, th.block * DR)
    pb = O.Problem(mesh=sc.mesh, prior=prior, theta=th, poses=sc.poses, y=sc.y, labels=sc.labels, u=sc.u, dr=DR,
                   chunk=4, temper=TEMPER, first_return=first_return.FirstReturn(sc.r0),
                   horizon=horizon.Horizon(use=blocks))
    faces = scored_faces(pb, sc.d0, batch=32)
    prior = dataclasses.replace(prior, slope_faces=faces, slope_mean=slope_mean(prior, sc.d0, beta, SLOPE_COARSE))
    pb = dataclasses.replace(pb, prior=prior)
    return with_ratio(pb, sc.d0, ping_times(sc), SLOPEC_RATIO, log=quiet) if ratio else pb


def slopec_reassign(scene: TwoPassScene) -> Callable[[O.Problem, np.ndarray, list[np.ndarray], list[np.ndarray]], O.Problem]:
    """Ola's per-step reassignment (`loop.ratio_from_render`) of the slopec ring cells for the scene's ping times."""
    times = ping_times(scene)
    return lambda pb, d, S, fp: ratio_from_render(pb, S, fp, times, SLOPEC_RATIO)
