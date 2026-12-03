r"""`scripts/infer.py`'s output for the scoring scripts: the Laplace precision and the seen vertices (`save_precision`)."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from bbf import mesh as M

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))  # infer.py imports its neighbours as modules
import infer as infer_script  # after the path above


def test_save_precision_writes_what_the_scoring_scripts_read(tmp_path):
    """<stem>_H.npz holds the precision in CSR parts, its free rows and the vertex count; <stem>_seen.npz the number of
    scored faces at each vertex. Read back the way `scripts/joint_nees.py` and `scripts/twin_slope_map.py` read them."""
    m = M.build(0.0, 6.0, 0.0, 5.0, h=1.0)
    n = m.n_vertices
    rng = np.random.default_rng(0)
    A = sp.random(n + 7, n + 7, density=0.05, random_state=1)
    H = sp.csc_matrix(A @ A.T + sp.identity(n + 7))  # depths, a trend and a few gains, as the run's augmented vector
    free = np.ones(n + 7, bool)
    free[n + 3] = False
    faces = rng.random(len(m.triangles)) < 0.3
    out = {"precision": H, "precision_free": free, "scored_faces": faces}
    path = tmp_path / "run.npz"
    infer_script.save_precision(path, out, m)
    z = np.load(tmp_path / "run_H.npz")
    back = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    assert back.shape == H.shape and abs(back - H).max() == 0.0
    np.testing.assert_array_equal(z["free"], free)
    assert int(z["n"]) == n
    count = np.load(tmp_path / "run_seen.npz")["count"]
    expect = np.zeros(n, int)
    for f in np.flatnonzero(faces):
        for i in m.triangles[f]:
            expect[i] += 1
    np.testing.assert_array_equal(count, expect)
    assert (count > 0).sum() < n  # some vertices are unseen
    # without the scored faces (the slope factor everywhere) there is no seen file
    infer_script.save_precision(tmp_path / "all.npz", {"precision": H, "precision_free": free}, m)
    assert (tmp_path / "all_H.npz").exists() and not (tmp_path / "all_seen.npz").exists()


def test_saved_theta_round_trips_with_roughness_and_model_error():
    """`theta_io` keeps every field a fit sets, the facet roughness and the ping factor's model error among them (a twin
    rendered from the saved theta must be the fitted model); a state saved before those fields existed reads them as 0."""
    import dataclasses

    import theta_io

    from bbf.ping import Theta

    th = Theta(noise=1e-7, L=0.6, eps=0.02, eta=1e-6, zeta=1e-6, ell=1.0, log_kappa_mean=0.0, log_kappa_std=1.0,
               roughness=0.1, model_sd=0.5)
    saved = theta_io.theta_arrays(th)
    back = theta_io.theta_from(saved)
    for f in dataclasses.fields(Theta):
        np.testing.assert_array_equal(np.asarray(getattr(back, f.name)), np.asarray(getattr(th, f.name)), err_msg=f.name)
    old = {k: v for k, v in saved.items() if k not in ("theta_roughness", "theta_model_sd")}
    assert theta_io.theta_from(old).roughness == 0.0 and theta_io.theta_from(old).model_sd == 0.0
