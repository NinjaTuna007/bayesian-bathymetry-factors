"""The GTSAM Gauss-Newton driver and Laplace step against Ola's `gauss_newton` and the inverse of his H."""
import dataclasses
import importlib
from collections.abc import Callable

import numpy as np
import pytest
from gtsam_scene import (
    COARSE,
    DEPTH,
    DR,
    TwoPassScene,
    quiet,
    slopec_problem,
    slopec_reassign,
)

from bbf import prior as PR
from bbf.inference import ggn
from bbf.inference import objective as O
from bbf.inference.gauss_newton import gauss_newton as ola_gauss_newton
from bbf.inference.loop import jacobians
from bbf.ping import first_return, horizon
from bbf_gtsam.gauss_newton import gauss_newton
from bbf_gtsam.laplace import laplace

STEPS = 4
# the drivers' modules (`bbf.inference` re-exports the function under the module's name)
ola_module = importlib.import_module("bbf.inference.gauss_newton")
gtsam_module = importlib.import_module("bbf_gtsam.gauss_newton")


def geometry_problem(scene: TwoPassScene) -> O.Problem:
    """The two-pass scene as Ola's problem: constant mean, first return, horizon and Student-t slope, no ratio match."""
    sc = scene
    prior = PR.Prior(sc.mesh, 5.0, 2.0, mu_beta=np.array([DEPTH]), Sigma_beta=np.array([[25.0]]), slope=0.2, slope_nu=1.0)
    pb = O.Problem(mesh=sc.mesh, prior=prior, theta=sc.theta, poses=sc.poses, y=sc.y, labels=sc.labels, u=sc.u, dr=DR,
                   chunk=4)
    blocks = horizon.scored_blocks(sc.labels, None, None, sc.theta.block * DR)
    return dataclasses.replace(pb, first_return=first_return.FirstReturn(sc.r0), horizon=horizon.Horizon(use=blocks))


@pytest.mark.parametrize("slopec", [False, True])
def test_iterates_are_ola_iterates(two_pass: TwoPassScene, slopec: bool) -> None:
    """Same start, same J: every accepted step's log posterior, lambda and the final point agree with Ola's. slopec:
    twin3slopec's model as `loop.infer` runs it, with the Jacobians retaken after every step, the coarse ladder and the
    ring cells reassigned after every step."""
    pb = slopec_problem(two_pass) if slopec else geometry_problem(two_pass)
    d0, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d0)
    kw = {"relin": lambda d: jacobians(pb, d), "coarse": COARSE, "reassign": slopec_reassign(two_pass)} if slopec else {}
    d1, b1, h1 = ola_gauss_newton(pb, d0, beta, J, max_iter=STEPS, log=quiet, **kw)
    d2, b2, h2 = gauss_newton(pb, d0, beta, J, max_iter=STEPS, log=quiet, **kw)
    assert len(h1) == len(h2) > 2
    np.testing.assert_allclose([h["ell"] for h in h2], [h["ell"] for h in h1], rtol=1e-8)
    np.testing.assert_allclose([h["lam"] for h in h2], [h["lam"] for h in h1], rtol=1e-12)
    np.testing.assert_allclose(d2, d1, atol=1e-6)
    np.testing.assert_allclose(b2, b1, atol=1e-6)


def test_laplace_is_the_inverse_of_ola_H(two_pass: TwoPassScene) -> None:
    """On the slopec problem: the precision is Ola's H in his layout, and GTSAM's marginals the diagonal of its inverse
    (his laplace estimates the same by Monte Carlo)."""
    pb = slopec_problem(two_pass)
    d0, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d0)
    _, _, det = O.value_and_grad(pb, d0, beta)
    H = ggn.assemble(pb, J, det["S"], det["u"], fr=det["first_return"], hz=det["horizon"],
                     prior=pb.prior.at(d0, beta), u_ratio=det["u_ratio"]).toarray()
    var = np.diag(np.linalg.inv(H))
    lay = ggn.layout(pb)
    out = laplace(pb, d0, beta, J)
    np.testing.assert_allclose(out["H"].toarray(), H, rtol=1e-9, atol=1e-9 * np.abs(H).max())
    assert out["free"].shape == (lay["size"],) and out["free"].all()
    np.testing.assert_allclose(out["sd_d"], np.sqrt(var[: lay["n"]]), rtol=1e-6)
    np.testing.assert_allclose(out["sd_beta"], np.sqrt(var[lay["beta"]: lay["beta"] + 1]), rtol=1e-6)


def spoiled(value: Callable[..., float], calls: list[str]) -> Callable[..., float]:
    """`objective.value` with every 4th trial non-finite and the one after it a million lower: forces the drivers'
    non-finite, rejection and coarse-halving branches the same way in both, since both call it trial by trial."""
    def wrapped(*args: object, **kwargs: object) -> float:
        i = len(calls)
        v = value(*args, **kwargs)
        kind = ("nonfinite", "rejected", "plain", "plain")[i % 4]
        calls.append(kind)
        return -np.inf if kind == "nonfinite" else v - 1e6 if kind == "rejected" else v
    return wrapped


@pytest.mark.parametrize("coarse", [None, COARSE])
def test_iterates_are_ola_iterates_through_rejections(two_pass: TwoPassScene, monkeypatch: pytest.MonkeyPatch,
                                                      coarse: tuple[float, ...] | None) -> None:
    """With trials spoiled (`spoiled`), in both drivers alike: without the ladder, non-finite and rejected damped steps
    raise lambda; with it, the spoiled trials fall on the coarse steps, which halve. Every accepted step's log posterior
    and lambda, and the point, are Ola's."""
    pb = geometry_problem(two_pass)
    d0, beta = two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d0)
    out = []
    for module, driver in ((ola_module, ola_gauss_newton), (gtsam_module, gauss_newton)):
        calls: list[str] = []
        monkeypatch.setattr(module, "value", spoiled(O.value, calls))
        out.append((driver(pb, d0, beta, J, max_iter=STEPS, coarse=coarse, log=quiet), calls))
    (d1, b1, h1), c1 = out[0]
    (d2, b2, h2), c2 = out[1]
    assert c1 == c2 and c1.count("rejected") >= 2 and c1.count("nonfinite") >= 2  # the same trials, the branches taken
    assert len(h1) == len(h2) > 2
    np.testing.assert_allclose([h["ell"] for h in h2], [h["ell"] for h in h1], rtol=1e-8)
    np.testing.assert_allclose([h["lam"] for h in h2], [h["lam"] for h in h1], rtol=1e-12)
    np.testing.assert_allclose(d2, d1, atol=1e-6)
    np.testing.assert_allclose(b2, b1, atol=1e-6)
