"""The GTSAM ratio-match factors (one per matched cell) and the driver's coarse step and per-step reassignment, against Ola."""
import dataclasses

import numpy as np
import pytest

from bbf import prior as PR
from bbf.inference import ggn
from bbf.inference import objective as O
from bbf.inference.gauss_newton import gauss_newton as ola_gauss_newton
from bbf.inference.loop import jacobians, ratio_from_render, with_ratio
from bbf.match.ratio import RatioMatch
from bbf_gtsam.gauss_newton import Reassign, gauss_newton
from bbf_gtsam.keys import B
from bbf_gtsam.laplace import laplace
from bbf_gtsam.posterior import posterior_graph
from gtsam_scene import DEPTH, DR, Ordering, TwoPassScene

STEPS = 4
COARSE = 4.0  # grid spacing (m) of the coarse step in the tests


def quiet(_: str) -> None:
    """A log that drops every line."""


def ping_times(scene: TwoPassScene) -> list[np.ndarray]:
    """Per pass (n,): ping times 0.1 s apart, the passes 100 s apart (so each pass is its own visit)."""
    return [np.arange(len(p)) * 0.1 + 100.0 * i for i, p in enumerate(scene.poses)]


def ratio_problem(scene: TwoPassScene, cells: str) -> O.Problem:
    """The two-pass scene as Ola's problem with the ratio match at the start: held gains and shapes, model error 0.3, temper 0.5."""
    sc = scene
    prior = PR.Prior(sc.mesh, 5.0, 2.0, mu_beta=np.array([DEPTH]), Sigma_beta=np.array([[25.0]]))
    pb = O.Problem(mesh=sc.mesh, prior=prior, theta=sc.theta, poses=sc.poses, y=sc.y, labels=sc.labels, u=sc.u, dr=DR,
                   chunk=4, temper=0.5)
    return with_ratio(pb, sc.d0, ping_times(sc), RatioMatch(cells=cells, model_sd=0.3), log=quiet)


@pytest.fixture(scope="module", params=["ring", "square"])
def ratio(request: pytest.FixtureRequest, two_pass: TwoPassScene) -> O.Problem:
    return ratio_problem(two_pass, request.param)


def test_cells_are_matched(ratio: O.Problem) -> None:
    assert ratio.ratio is not None and ratio.ratio.n_cells > 20 and ratio.ratio.shape is not None


def test_graph_is_ola_ggn_and_gradient(ratio: O.Problem, two_pass: TwoPassScene, ordering: Ordering) -> None:
    """Linearised at the start, the graph's H is Ola's `ggn.assemble` with the ratio rows, and its gradient (rows plus
    remainders) his `value_and_grad`, entry by entry in his layout."""
    pb, d0, beta = ratio, two_pass.d0, np.array([DEPTH])
    _, (gd, gb), det = O.value_and_grad(pb, d0, beta)
    J = jacobians(pb, d0)
    H = ggn.assemble(pb, J, det["S"], det["u"], u_ratio=det["u_ratio"], prior=pb.prior.at(d0, beta)).toarray()
    post = posterior_graph(pb, J, d0, beta, None, det["u"], O.data_term(pb))
    n = pb.mesh.n_vertices
    Hg, eta = post.graph.linearize(post.values).hessian(ordering(n, False, B(0), post.u_keys))
    rem_d, _ = post.remainder(n, False)
    g = np.ravel(eta).copy()
    g[:n] += rem_d
    np.testing.assert_allclose(Hg, H, rtol=1e-9, atol=1e-9 * np.abs(H).max())
    lay = ggn.layout(pb)
    np.testing.assert_allclose(g[:n], gd, rtol=1e-8, atol=1e-8 * np.abs(gd).max())
    np.testing.assert_allclose(g[lay["beta"]: lay["beta"] + 1], gb, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(g[lay["u"]:], 0.0, atol=1e-6 * np.abs(gd).max())  # u sits at its mode


def test_cell_rows_carry_most_of_the_match_gradient(ratio: O.Problem, two_pass: TwoPassScene) -> None:
    """At the point J is taken, the cell rows carry the match's gradient: its remainder is rounding next to it."""
    pb, d0, beta = ratio, two_pass.d0, np.array([DEPTH])
    _, _, det = O.value_and_grad(pb, d0, beta)
    post = posterior_graph(pb, jacobians(pb, d0), d0, beta, None, det["u"], O.data_term(pb))
    assert np.abs(post.match_remainder).max() < 1e-6 * np.abs(det["grad_d_data"]).max()


def reassign_for(scene: TwoPassScene, rm: RatioMatch) -> Reassign:
    """Ola's per-step reassignment (`loop.ratio_from_render`) for the scene's ping times."""
    times = ping_times(scene)
    return lambda pb, d, S, fp: ratio_from_render(pb, S, fp, times, rm)


@pytest.mark.parametrize("coarse,per_step", [(None, False), (COARSE, False), (None, True)])
def test_iterates_are_ola_iterates(two_pass: TwoPassScene, coarse: float | None, per_step: bool) -> None:
    """Ring cells: plain, with the coarse step, and with the visits reassigned after every step; same steps as Ola's."""
    pb, d0, beta = ratio_problem(two_pass, "ring"), two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d0)
    re = reassign_for(two_pass, RatioMatch(cells="ring", model_sd=0.3)) if per_step else None
    d1, b1, _, _, h1 = ola_gauss_newton(pb, d0, beta, J, max_iter=STEPS, coarse=coarse, reassign=re, log=quiet)
    d2, b2, _, _, h2 = gauss_newton(pb, d0, beta, J, max_iter=STEPS, coarse=coarse, reassign=re, log=quiet)
    assert len(h1) == len(h2) > 2
    np.testing.assert_allclose([h["ell"] for h in h2], [h["ell"] for h in h1], rtol=1e-8)
    np.testing.assert_allclose([h["lam"] for h in h2], [h["lam"] for h in h1], rtol=1e-12)
    np.testing.assert_allclose(d2, d1, atol=1e-6)
    np.testing.assert_allclose(b2, b1, atol=1e-6)


def test_laplace_is_the_inverse_of_ola_H(two_pass: TwoPassScene) -> None:
    """With the ratio match, GTSAM's marginals equal the diagonal of the inverse of Ola's H."""
    pb, d0, beta = ratio_problem(two_pass, "ring"), two_pass.d0, np.array([DEPTH])
    J = jacobians(pb, d0)
    _, _, det = O.value_and_grad(pb, d0, beta)
    H = ggn.assemble(pb, J, det["S"], det["u"], u_ratio=det["u_ratio"], prior=pb.prior.at(d0, beta)).toarray()
    var = np.diag(np.linalg.inv(H))
    lay = ggn.layout(pb)
    out = laplace(pb, d0, beta, J)
    np.testing.assert_allclose(out["sd_d"], np.sqrt(var[: lay["n"]]), rtol=1e-6)


def test_no_matched_cells_no_cell_factors(two_pass: TwoPassScene) -> None:
    """Without matched cells (an assignment with no visits) the graph has no cell factors and a zero match remainder."""
    pb = ratio_problem(two_pass, "ring")
    assert pb.ratio is not None
    empty = dataclasses.replace(pb.ratio, unit=[np.full(u.shape, -1) for u in pb.ratio.unit],
                                unit_cell=np.zeros(0, int), n_cells=0, Y=np.zeros(0), shape=np.zeros(0))
    pb = dataclasses.replace(pb, ratio=empty)
    d0, beta = two_pass.d0, np.array([DEPTH])
    _, _, det = O.value_and_grad(pb, d0, beta)
    post = posterior_graph(pb, jacobians(pb, d0), d0, beta, None, det["u"], O.data_term(pb))
    np.testing.assert_array_equal(post.match_remainder, 0.0)
