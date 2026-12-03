"""The GTSAM ping factors against Ola's GGN and gradient."""
import dataclasses

import gtsam
import numpy as np
import pytest
from gtsam_scene import DEPTH, DR, PING_MODEL_SD, ROUGHNESS, Ordering, TwoPassScene

from bbf import prior as PR
from bbf.inference import ggn
from bbf.inference import objective as O
from bbf.inference.loop import jacobians
from bbf_gtsam import B, LinearizationPoint, insert_per_vertex, prior_graph
from bbf_gtsam.ping import PingContext, insert_u, ping_graph


def ping_problem(scene: TwoPassScene, slopec: bool) -> O.Problem:
    """The two-pass scene as Ola's problem with a planar trend; with `slopec`, his ping factor with model error and
    the roughness facet law (twin3slopec's)."""
    sc = scene
    th = dataclasses.replace(sc.theta, model_sd=PING_MODEL_SD, roughness=ROUGHNESS) if slopec else sc.theta
    prior = PR.Prior(sc.mesh, 5.0, 2.0, mu_beta=np.array([0.0, 0.0, DEPTH]), Sigma_beta=np.diag([0.01, 0.01, 25.0]))
    return O.Problem(mesh=sc.mesh, prior=prior, theta=th, poses=sc.poses, y=sc.y, labels=sc.labels, u=sc.u, dr=DR, chunk=4)


def graph_and_ola(pb: O.Problem,
                  d: np.ndarray,
                  beta: np.ndarray,
                  ordering: Ordering) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The ping and prior graph linearized at (d, beta, u_hat), and Ola's (H, g) at the same point."""
    _, (gd, gb), det = O.value_and_grad(pb, d, beta)
    J = jacobians(pb, d)
    H = ggn.assemble(pb, J, det["S"], det["u"]).toarray()
    lay = ggn.layout(pb)
    g = np.zeros(lay["size"])
    g[: lay["n"]], g[lay["beta"]: lay["beta"] + lay["n_beta"]] = gd, gb
    ctx = PingContext(pb, LinearizationPoint(np.asarray(d, float)), O.data_term(pb), J)
    graph, _ = ping_graph(ctx)
    graph.push_back(prior_graph(pb.prior))
    vals = insert_per_vertex(gtsam.Values(), d)
    vals.insert(B(0), beta)
    insert_u(vals, ctx, det["u"])
    Hg, eta = graph.linearize(vals).hessian(ordering(pb.mesh.n_vertices, B(0), ctx.u_keys()))
    return Hg, np.ravel(eta), H, g


@pytest.mark.parametrize("slopec", [False, True])
def test_ping_graph_reproduces_ola_ggn_and_gradient(two_pass: TwoPassScene, slopec: bool, ordering: Ordering) -> None:
    pb, beta = ping_problem(two_pass, slopec), np.array([0.0, 0.0, DEPTH])
    Hg, eta, H, g = graph_and_ola(pb, two_pass.d0, beta, ordering)
    assert Hg.shape == H.shape
    np.testing.assert_allclose(Hg, H, rtol=1e-6, atol=1e-8 * np.abs(H).max())
    np.testing.assert_allclose(eta, g, rtol=1e-5, atol=1e-6 * np.abs(g).max())
    assert np.abs(g[: pb.mesh.n_vertices] - pb.prior.grad(two_pass.d0, beta)[0]).max() > 0  # the data term is in there


def test_gtsam_step_is_ola_step(two_pass: TwoPassScene, ordering: Ordering) -> None:
    """One undamped Gauss-Newton step from GTSAM's elimination equals the solve of Ola's system."""
    pb, beta = ping_problem(two_pass, True), np.array([0.0, 0.0, DEPTH])
    Hg, eta, H, g = graph_and_ola(pb, two_pass.d0, beta, ordering)
    np.testing.assert_allclose(np.linalg.solve(Hg, eta), np.linalg.solve(H, g), rtol=1e-4,
                               atol=1e-6 * np.abs(np.linalg.solve(H, g)).max())
