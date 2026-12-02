"""Test setup for the GTSAM port: `bbf` needs float64 on the CPU (as Ola's tests/conftest.py sets it); shared fixtures."""
from collections.abc import Iterable

import gtsam
import jax
import pytest

from bbf_gtsam.keys import B, D, R
from gtsam_scene import Ordering, TwoPassScene, two_pass_scene

# float32 clips 1 - 1e-12 to 1 in the shadow rows
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")


def _ordering(n: int,
              field: bool = False,
              beta_key: int | None = B(0),
              u_keys: Iterable[int] = ()) -> gtsam.Ordering:
    """Keys in Ola's augmented order (`bbf.inference.ggn.layout`): depths, then xi, then beta, then the u's as given."""
    o = gtsam.Ordering()
    for i in range(n):
        o.push_back(D(i))
    if field:
        for i in range(n):
            o.push_back(R(i))
    if beta_key is not None:
        o.push_back(beta_key)
    for k in u_keys:
        o.push_back(k)
    return o


@pytest.fixture
def ordering() -> Ordering:
    """`_ordering`: the GTSAM key ordering that matches Ola's `ggn.layout`, to compare Hessians entry by entry."""
    return _ordering


@pytest.fixture(scope="session")
def two_pass() -> TwoPassScene:
    """Ola's two-pass synthetic scene, built once for all test modules."""
    return two_pass_scene()
