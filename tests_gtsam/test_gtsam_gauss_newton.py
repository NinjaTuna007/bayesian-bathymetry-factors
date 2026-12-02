"""The GTSAM Gauss-Newton driver and Laplace step against Ola's `gauss_newton` and the inverse of his H."""
import dataclasses

import numpy as np
import pytest

from bbf import match as Mt
from bbf import prior as PR
from bbf.inference import ggn
from bbf.inference import objective as O
from bbf.inference.gauss_newton import gauss_newton as ola_gauss_newton
from bbf.inference.loop import jacobians
from bbf.ping import first_return
from bbf.ping import horizon
from bbf_gtsam.gauss_newton import gauss_newton
from bbf_gtsam.laplace import laplace
from gtsam_scene import DEPTH, DR, TwoPassScene

STEPS = 4


def quiet(_: str) -> None:
    """A log that drops every line."""


def problem(scene: TwoPassScene, field: bool, geometry: bool) -> O.Problem:
    """The two-pass scene as Ola's problem: constant mean, with the reflectivity field, or with first return, horizon and Student-t slope."""
    sc = scene
    prior = PR.Prior(sc.mesh, 5.0, 2.0, mu_beta=np.array([DEPTH]), Sigma_beta=np.array([[25.0]]),
                     slope=0.2 if geometry else None, slope_nu=1.0 if geometry else None)
    pb = O.Problem(mesh=sc.mesh, prior=prior, theta=sc.theta, poses=sc.poses, y=sc.y, labels=sc.labels, u=sc.u, dr=DR,
                   chunk=4, refl=Mt.Reflectivity(sc.mesh, 4.0, 0.7) if field else None)
    if geometry:
        blocks = horizon.scored_blocks(sc.labels, None, None, sc.theta.block * DR)
        pb = dataclasses.replace(pb, first_return=first_return.FirstReturn(sc.r0), horizon=horizon.Horizon(use=blocks))
    return pb


@pytest.mark.parametrize("field,geometry", [(True, False), (False, True)])
def test_iterates_are_ola_iterates(two_pass: TwoPassScene, field: bool, geometry: bool) -> None:
    """Same start, same frozen J: every accepted step's log posterior, lambda and the final point agree with Ola's."""
    pb = problem(two_pass, field, geometry)
    d0, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d0, np.zeros(pb.mesh.n_vertices) if field else None)
    d1, b1, _, x1, h1 = ola_gauss_newton(pb, d0, beta, J, max_iter=STEPS, log=quiet)
    d2, b2, _, x2, h2 = gauss_newton(pb, d0, beta, J, max_iter=STEPS, log=quiet)
    assert len(h1) == len(h2) > 2
    np.testing.assert_allclose([h["ell"] for h in h2], [h["ell"] for h in h1], rtol=1e-8)
    np.testing.assert_allclose([h["lam"] for h in h2], [h["lam"] for h in h1], rtol=1e-12)
    np.testing.assert_allclose(d2, d1, atol=1e-6)
    np.testing.assert_allclose(b2, b1, atol=1e-6)
    if field:
        np.testing.assert_allclose(x2, x1, atol=1e-6)


def test_hold_depths_moves_only_the_field(two_pass: TwoPassScene) -> None:
    pb = problem(two_pass, True, False)
    d0, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d0, np.zeros(pb.mesh.n_vertices))
    _, _, _, x1, h1 = ola_gauss_newton(pb, d0, beta, J, max_iter=2, hold_depths=True, log=quiet)
    d2, b2, _, x2, h2 = gauss_newton(pb, d0, beta, J, max_iter=2, hold_depths=True, log=quiet)
    np.testing.assert_array_equal(d2, d0)
    np.testing.assert_array_equal(b2, beta)
    np.testing.assert_allclose(x2, x1, atol=1e-6)
    np.testing.assert_allclose([h["ell"] for h in h2], [h["ell"] for h in h1], rtol=1e-8)


def test_laplace_is_the_inverse_of_ola_H(two_pass: TwoPassScene) -> None:
    """GTSAM's marginals equal the diagonal of the inverse of Ola's H (his laplace estimates the same by Monte Carlo)."""
    pb = problem(two_pass, False, True)
    d0, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d0, None)
    _, _, det = O.value_and_grad(pb, d0, beta)
    H = ggn.assemble(pb, J, det["S"], det["u"], fr=det["first_return"], hz=det["horizon"],
                     prior=pb.prior.at(d0, beta)).toarray()
    var = np.diag(np.linalg.inv(H))
    lay = ggn.layout(pb)
    out = laplace(pb, d0, beta, J)
    np.testing.assert_allclose(out["sd_d"], np.sqrt(var[: lay["n"]]), rtol=1e-6)
    np.testing.assert_allclose(out["sd_beta"], np.sqrt(var[lay["beta"]: lay["beta"] + 1]), rtol=1e-6)
