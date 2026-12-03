"""`bbf.inference.loop.infer` with the GTSAM driver (`gn=`, `lap=`, as `scripts/infer.py --gtsam` passes them) against Ola's."""
import dataclasses
from functools import partial

import numpy as np
import pytest
from gtsam_scene import (
    COARSE,
    DEPTH,
    DR,
    PING_MODEL_SD,
    ROUGHNESS,
    SLOPE,
    SLOPE_COARSE,
    SLOPE_NU,
    SLOPEC_RATIO,
    TwoPassScene,
    quiet,
)

from bbf import prior as PR
from bbf.inference import init as I
from bbf.inference.loop import infer
from bbf.io import Pass
from bbf.ping.first_return import FirstReturn
from bbf.ping.horizon import Horizon
from bbf_gtsam.gauss_newton import gauss_newton as gtsam_gauss_newton
from bbf_gtsam.laplace import laplace as gtsam_laplace


@pytest.fixture(scope="module")
def runs(two_pass: TwoPassScene) -> tuple[dict, dict]:
    """One round of three steps of the script's model on the two-pass scene, with Ola's driver and with GTSAM's.

    The settings are `scripts/infer.py`'s `infer(...)` call (twin3slopec), scaled to the scene's 4 pings a pass: the
    far edges, gains tied, the ratio match on ring cells reassigned every step, the coarse ladder, the slope factor on
    the seen faces about the coarse surface, and the Laplace step at the end. The shape fit and the 49-start mode
    search are left out: they act before and inside the data term both drivers share, and would double the run.
    """
    sc = two_pass
    passes = [Pass(name=f"p{i}", poses=x, y=y, dr=DR, t=np.arange(len(x)) * 0.1 + 100.0 * i)
              for i, (x, y) in enumerate(zip(sc.poses, sc.y, strict=True))]
    th = dataclasses.replace(sc.theta, model_sd=PING_MODEL_SD, roughness=ROUGHNESS)
    r0 = [I.first_echo(p, th) for p in passes]
    beta0 = np.array([DEPTH])
    prior = PR.Prior(sc.mesh, 5.0, 8.0, mu_beta=beta0, Sigma_beta=np.array([[100.0]]), slope=SLOPE, slope_nu=SLOPE_NU)
    run = partial(infer, passes, sc.mesh, prior, th, sc.d0, beta0, sc.u, rounds=1, inner=3, calib_every=2, chunk=4,
                  first_return=FirstReturn(r0), min_range=8.0, horizon=Horizon(), temper=[0.3], kappa_std=0.2,
                  far_edge=True, far_extent=0.0, ratio=SLOPEC_RATIO, coarse=list(COARSE), slope_seen=True,
                  slope_coarse=SLOPE_COARSE, onset_after=1.0, laplace_samples=20, log=quiet)
    return run(), run(gn=gtsam_gauss_newton, lap=gtsam_laplace)


def test_the_gtsam_driver_takes_ola_steps(runs: tuple[dict, dict]) -> None:
    """Every accepted step's log posterior and lambda, and the final depths and trend, are Ola's."""
    ola, ours = runs
    h1, h2 = ola["history"][0]["gn"], ours["history"][0]["gn"]
    assert len(h1) == len(h2) > 2
    np.testing.assert_allclose([h["ell"] for h in h2], [h["ell"] for h in h1], rtol=1e-8)
    np.testing.assert_allclose([h["lam"] for h in h2], [h["lam"] for h in h1], rtol=1e-12)
    np.testing.assert_allclose(ours["d"], ola["d"], atol=1e-6)
    np.testing.assert_allclose(ours["beta"], ola["beta"], atol=1e-6)


def test_the_gtsam_laplace_step_is_exact(runs: tuple[dict, dict]) -> None:
    """The stored precision is Ola's, and the depth sds are its exact marginals, which Ola's Monte Carlo estimates."""
    ola, ours = runs
    H = ola["precision"].toarray()
    np.testing.assert_allclose(ours["precision"].toarray(), H, rtol=1e-9, atol=1e-9 * np.abs(H).max())
    np.testing.assert_array_equal(ours["precision_free"], ola["precision_free"])
    np.testing.assert_array_equal(ours["scored_faces"], ola["scored_faces"])
    n = len(ours["d"])
    np.testing.assert_allclose(ours["sd_d"], np.sqrt(np.diag(np.linalg.inv(H))[:n]), rtol=1e-6)
    # 20 samples of Ola's Rao-Blackwellized estimate: same scale, not the same numbers
    assert np.median(np.abs(np.log(ola["sd_d"] / ours["sd_d"]))) < 0.2
