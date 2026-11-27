"""The GTSAM prior factors against Ola's `bbf.prior` and `bbf.match.Reflectivity`."""
import gtsam
import numpy as np
import pytest

from bbf import mesh as M
from bbf import prior as P
from bbf.match.reflectivity import Reflectivity
from bbf_gtsam import B, D, R, element_operator, insert_per_vertex, prior_graph, reflectivity_graph, spde_sqrt
from gtsam_scene import Ordering


@pytest.fixture(scope="module")
def small() -> M.Mesh:
    return M.build(0.0, 6.0, 0.0, 5.0, h=1.0, origin=(3.0, 2.5))


def make_prior(m: M.Mesh, alpha: int, n_beta: int) -> P.Prior:
    """A prior on m with random trend mean and covariance (seeded by alpha and n_beta)."""
    rng = np.random.default_rng(alpha * 10 + n_beta)
    A = rng.standard_normal((n_beta, n_beta))
    return P.Prior(m, rho=3.0, sigma=0.5, mu_beta=rng.standard_normal(n_beta), Sigma_beta=A @ A.T + np.eye(n_beta),
                   alpha=alpha)


def point(m: M.Mesh, prior: P.Prior, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A rough tilted seabed on m and a trend near the prior's mean."""
    rng = np.random.default_rng(seed)
    v = m.vertices
    d = 20.0 + 0.3 * v[:, 0] - 0.1 * v[:, 1] + 0.5 * np.sin(v[:, 0]) * np.cos(v[:, 1] / 2) + 0.1 * rng.standard_normal(len(v))
    beta = np.atleast_1d(prior.mu_beta) + 0.2 * rng.standard_normal(prior.n_beta)
    return d, beta


@pytest.mark.parametrize("alpha", [2, 3])
def test_square_root_reproduces_precision(small: M.Mesh, alpha: int) -> None:
    Rm, groups = spde_sqrt(small, 3.0, 0.5, alpha)
    L = P.precision(small, 3.0, 0.5, alpha).toarray()
    np.testing.assert_allclose((Rm.T @ Rm).toarray(), L, rtol=1e-10, atol=1e-12 * np.abs(L).max())
    assert sum(len(g) for g in groups) == Rm.shape[0]
    if alpha == 2:  # one row per vertex on its one-ring
        assert np.diff(Rm.indptr).max() == 7


def test_element_operators_sum_to_operator(small: M.Mesh) -> None:
    Ke = element_operator(small, 3.0, 2)
    K = np.zeros((small.n_vertices,) * 2)
    for t, k in zip(small.triangles, Ke):
        K[np.ix_(t, t)] += k
    np.testing.assert_allclose(K, P.operator(small, 3.0, 2).toarray(), atol=1e-12)


@pytest.mark.parametrize("alpha,n_beta", [(2, 3), (2, 1), (3, 3)])
def test_prior_graph_matches_ola(small: M.Mesh, alpha: int, n_beta: int, ordering: Ordering) -> None:
    """Error = -log p, Hessian = joint precision, information vector = gradient of log p."""
    prior = make_prior(small, alpha, n_beta)
    d, beta = point(small, prior)
    g = prior_graph(prior)
    vals = insert_per_vertex(gtsam.Values(), d)
    vals.insert(B(0), beta)
    assert g.error(vals) == pytest.approx(-prior.log_density(d, beta), rel=1e-10)
    lin = g.linearize(vals)
    H, eta = lin.hessian(ordering(small.n_vertices))
    Hp = prior.joint_precision().toarray()
    np.testing.assert_allclose(H, Hp, rtol=1e-9, atol=1e-10 * np.abs(Hp).max())
    gd, gb = prior.grad(d, beta)
    np.testing.assert_allclose(np.ravel(eta), np.concatenate([gd, gb]), rtol=1e-9, atol=1e-9 * np.abs(gd).max())


def test_prior_graph_mode_is_ola_mode(small: M.Mesh) -> None:
    """Without data the mode is the trend at mu_beta; one GTSAM solve from anywhere lands there."""
    prior = make_prior(small, 2, 3)
    d, beta = point(small, prior, seed=3)
    vals = insert_per_vertex(gtsam.Values(), d)
    vals.insert(B(0), beta)
    delta = prior_graph(prior).linearize(vals).optimize()
    d_new = d + np.array([delta.at(D(i))[0] for i in range(small.n_vertices)])
    b_new = beta + delta.at(B(0))
    np.testing.assert_allclose(b_new, prior.mu_beta, atol=1e-8)
    np.testing.assert_allclose(d_new, prior.X @ prior.mu_beta, atol=1e-8)


@pytest.mark.parametrize("with_mean", [False, True])
def test_reflectivity_graph_matches_ola(small: M.Mesh, with_mean: bool) -> None:
    """Error, H and gradient of the field's prior are Ola's, about zero or about a known mean."""
    mean = 0.3 * np.sin(small.vertices[:, 0] / 2) if with_mean else None
    refl = Reflectivity(small, rho=2.0, sigma=0.7, mean=mean)
    xi = 0.4 * np.cos(small.vertices[:, 0]) * np.sin(small.vertices[:, 1] / 2)
    g = reflectivity_graph(refl)
    vals = insert_per_vertex(gtsam.Values(), xi, key=R)
    assert g.error(vals) == pytest.approx(-refl.log_density(xi), rel=1e-10)
    o = gtsam.Ordering()
    for i in range(small.n_vertices):
        o.push_back(R(i))
    H, eta = g.linearize(vals).hessian(o)
    L = refl.Lambda.toarray()
    np.testing.assert_allclose(H, L, rtol=1e-9, atol=1e-10 * np.abs(L).max())
    np.testing.assert_allclose(np.ravel(eta), refl.grad(xi), rtol=1e-9, atol=1e-9 * np.abs(refl.grad(xi)).max())


def linearised(prior: P.Prior,
               d: np.ndarray,
               beta: np.ndarray,
               ordering: Ordering) -> tuple[float, np.ndarray, np.ndarray]:
    """(error, H, eta) of the GTSAM prior graph at (d, beta), in Ola's (d, beta) order."""
    g = prior_graph(prior)
    vals = insert_per_vertex(gtsam.Values(), d)
    vals.insert(B(0), beta)
    H, eta = g.linearize(vals).hessian(ordering(prior.mesh.n_vertices))
    return g.error(vals), H, np.ravel(eta)


def test_bowl_design_matches_ola(small: M.Mesh, ordering: Ordering) -> None:
    """A trend from `bowl_design` (constant plus a rise across the track) goes through `Prior.X` unchanged."""
    tracks = np.column_stack([np.linspace(0.0, 6.0, 7), np.full(7, 2.5)])
    design = P.bowl_design(small, tracks, scale=2.0)
    prior = P.Prior(small, rho=3.0, sigma=0.5, mu_beta=np.array([20.0, 1.0]), Sigma_beta=np.diag([4.0, 1.0]),
                    design=design)
    d, beta = point(small, prior)
    err, H, eta = linearised(prior, d, beta, ordering)
    assert err == pytest.approx(-prior.log_density(d, beta), rel=1e-10)
    np.testing.assert_allclose(H, prior.joint_precision().toarray(), rtol=1e-9, atol=1e-10 * np.abs(H).max())
    np.testing.assert_allclose(eta, np.concatenate(prior.grad(d, beta)), rtol=1e-9, atol=1e-9 * np.abs(eta).max())


@pytest.mark.parametrize("nu", [None, 1.0])
@pytest.mark.parametrize("seen", [False, True])
def test_slope_factor_matches_ola(small: M.Mesh, nu: float | None, seen: bool, ordering: Ordering) -> None:
    """Gaussian slope: error, H and gradient are Ola's. Student-t: H is his reweighted `Prior.at(d, beta)`, the gradient
    exact. With `seen`, on every other face only (Ola's `slope_faces`)."""
    faces = (np.arange(len(small.triangles)) % 2 == 0) if seen else None
    prior = P.Prior(small, rho=3.0, sigma=0.5, mu_beta=np.array([20.0]), Sigma_beta=np.array([[4.0]]), slope=0.2,
                    slope_nu=nu, slope_faces=faces)
    d, beta = point(small, prior)
    err, H, eta = linearised(prior, d, beta, ordering)
    if nu is None:
        assert err == pytest.approx(-prior.log_density(d, beta), rel=1e-10)
    Hp = prior.at(d, beta).joint_precision().toarray()
    np.testing.assert_allclose(H, Hp, rtol=1e-9, atol=1e-10 * np.abs(Hp).max())
    np.testing.assert_allclose(eta, np.concatenate(prior.grad(d, beta)), rtol=1e-9, atol=1e-9 * np.abs(eta).max())


def test_element_operator_refuses_other_meshes() -> None:
    """Ola's mass and stiffness are closed forms of his equilateral lattice: on a stretched one the element matrices would not sum to them."""
    m = M.build(0.0, 6.0, 0.0, 5.0, h=1.0, origin=(3.0, 2.5))
    m.__dict__["vertices"] = m.vertices * np.array([1.0, 1.3])  # override the cached geometry
    with pytest.raises(ValueError, match="equilateral"):
        element_operator(m, 3.0, 2)
