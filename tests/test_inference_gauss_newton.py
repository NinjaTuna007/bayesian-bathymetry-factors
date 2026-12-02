import numpy as np


def test_coarse_basis_is_a_partition_of_unity_and_reproduces_planes():
    from bbf import mesh as M
    from bbf.inference.gauss_newton import coarse_basis

    m = M.build(0.0, 30.0, 0.0, 20.0, h=1.0)
    P = coarse_basis(m, 8.0)
    assert P.shape[0] == m.n_vertices and P.shape[1] < m.n_vertices / 20
    np.testing.assert_allclose(np.asarray(P.sum(axis=1)).ravel(), 1.0)
    assert P.min() >= 0.0
    # nodal values of a plane give the plane at the vertices: find the nodes by least squares
    plane = 0.3 * m.vertices[:, 0] - 0.2 * m.vertices[:, 1] + 5.0
    c = np.linalg.lstsq(P.toarray(), plane, rcond=None)[0]
    np.testing.assert_allclose(P @ c, plane, atol=1e-8)


def test_coarse_step_solves_the_projected_system():
    r"""`coarse_step` against a dense solve of :math:`Q^\top H Q q = Q^\top g`, :math:`Q = \mathrm{diag}(P, I_\beta, I_u)`, with the
    relative ridge: the depths move by :math:`P c`, and the trend and the gains take their parts of the same solve."""
    import scipy.sparse as sp

    from bbf import mesh as M
    from bbf.inference.gauss_newton import coarse_basis, coarse_step

    m = M.build(0.0, 20.0, 0.0, 12.0, h=1.0)
    n, nb, nu = m.n_vertices, 1, 6
    size = n + nb + nu
    lay = {"n": n, "beta": n, "n_beta": nb, "u": n + nb, "size": size}
    rng = np.random.default_rng(0)
    A = sp.random(size, size, density=0.02, random_state=2)
    H = sp.csc_matrix(A @ A.T + sp.diags(rng.uniform(0.5, 2.0, size)))
    g = rng.standard_normal(size)
    P = coarse_basis(m, 8.0)
    ridge = 1e-3
    delta = coarse_step(H, g, P, lay, ridge=ridge)
    Q = sp.block_diag([P, sp.identity(nb + nu)]).toarray()
    Hq = Q.T @ H.toarray() @ Q
    Hq += np.diag(ridge * np.diag(Hq))
    q = np.linalg.solve(Hq, Q.T @ g)
    np.testing.assert_allclose(delta, Q @ q, rtol=1e-9, atol=1e-12 * np.abs(Q @ q).max())
    assert np.abs(delta[n:]).min() > 0  # the trend and every gain move with the coarse depths
    # the depth part lies in the span of P: the coarse coefficients reproduce it
    c = np.linalg.lstsq(P.toarray(), delta[:n], rcond=None)[0]
    np.testing.assert_allclose(P @ c, delta[:n], atol=1e-10)
    # it is the Newton step in that subspace: the projected gradient vanishes after it (up to the ridge)
    np.testing.assert_allclose(Q.T @ (g - H @ delta), ridge * np.diag(Hq) / (1 + ridge) * q, rtol=1e-6, atol=1e-10)
