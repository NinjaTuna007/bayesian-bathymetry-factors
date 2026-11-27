"""The GTSAM ping factors (with the shadow term and the shared field) against Ola's GGN and gradient."""
import dataclasses

import gtsam
import numpy as np
import pytest

from bbf import match as Mt
from bbf import prior as PR
from bbf.inference import ggn
from bbf.inference import objective as O
from bbf.inference.loop import jacobians
from bbf_gtsam import B, LinearizationPoint, R, insert_per_vertex, prior_graph, reflectivity_graph
from bbf_gtsam.ping import PingContext, insert_u, ping_graph
from gtsam_scene import DEPTH, DR, Ordering, TwoPassScene

PingCase = tuple[O.Problem, np.ndarray, np.ndarray, np.ndarray]


@pytest.fixture(scope="module")
def problem(two_pass: TwoPassScene) -> PingCase:
    """The two-pass scene as Ola's problem with a planar trend and the reflectivity field, a start and a field."""
    sc = two_pass
    v = sc.mesh.vertices
    prior = PR.Prior(sc.mesh, 5.0, 2.0, mu_beta=np.array([0.0, 0.0, DEPTH]), Sigma_beta=np.diag([0.01, 0.01, 25.0]))
    pb = O.Problem(mesh=sc.mesh, prior=prior, theta=sc.theta, poses=sc.poses, y=sc.y, labels=sc.labels, u=sc.u, dr=DR,
                   chunk=4, refl=Mt.Reflectivity(sc.mesh, 4.0, 0.7))
    xi = np.asarray(0.4 * np.cos(v[:, 0] / 4) * np.sin(v[:, 1] / 3 + 1.0))
    return pb, sc.d0, np.array([0.0, 0.0, DEPTH]), xi


def graph_and_ola(pb: O.Problem,
                  d: np.ndarray,
                  beta: np.ndarray,
                  xi: np.ndarray | None,
                  ordering: Ordering) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """The full GTSAM graph linearised at (d, beta, xi, u_hat), and Ola's (H, g) at the same point."""
    _, (gd, gb), det = O.value_and_grad(pb, d, beta, xi=xi)
    field = pb.refl is not None
    J = jacobians(pb, d, xi if field else None)
    H = ggn.assemble(pb, J, det["S"], det["u"]).toarray()
    lay = ggn.layout(pb)
    g = np.zeros(lay["size"])
    g[: lay["n"]], g[lay["beta"]: lay["beta"] + lay["n_beta"]] = gd, gb
    if field:
        g[lay["xi"]: lay["xi"] + lay["n"]] = det["grad_xi"]
    ctx = PingContext(pb, LinearizationPoint(np.asarray(d, float), np.asarray(xi, float) if field else None), O.data_term(pb), J)
    graph, _ = ping_graph(ctx)
    graph.push_back(prior_graph(pb.prior))
    vals = insert_per_vertex(gtsam.Values(), d)
    vals.insert(B(0), beta)
    if field:
        graph.push_back(reflectivity_graph(pb.refl))
        insert_per_vertex(vals, xi, key=R)
    insert_u(vals, ctx, det["u"])
    Hg, eta = graph.linearize(vals).hessian(ordering(pb.mesh.n_vertices, field, B(0), ctx.u_keys()))
    return Hg, np.ravel(eta), H, g, det


@pytest.mark.parametrize("with_field", [True, False])
def test_ping_graph_reproduces_ola_ggn_and_gradient(problem: PingCase, with_field: bool, ordering: Ordering) -> None:
    pb, d0, beta, xi = problem
    if not with_field:
        pb, xi = dataclasses.replace(pb, refl=None), None
    Hg, eta, H, g, _ = graph_and_ola(pb, d0, beta, xi, ordering)
    assert Hg.shape == H.shape
    np.testing.assert_allclose(Hg, H, rtol=1e-6, atol=1e-8 * np.abs(H).max())
    np.testing.assert_allclose(eta, g, rtol=1e-5, atol=1e-6 * np.abs(g).max())
    assert np.abs(g[: pb.mesh.n_vertices] - pb.prior.grad(d0, beta)[0]).max() > 0  # the data term is in there


def test_gtsam_step_is_ola_step(problem: PingCase, ordering: Ordering) -> None:
    """One undamped Gauss-Newton step from GTSAM's elimination equals the solve of Ola's system."""
    pb, d0, beta, xi = problem
    Hg, eta, H, g, _ = graph_and_ola(pb, d0, beta, xi, ordering)
    np.testing.assert_allclose(np.linalg.solve(Hg, eta), np.linalg.solve(H, g), rtol=1e-4,
                               atol=1e-6 * np.abs(np.linalg.solve(H, g)).max())
