"""Test setup for the GTSAM port, as Ola's tests/conftest.py: float64 on the CPU, one OpenMP thread, the compilation cache; shared fixtures."""
import os
from collections.abc import Iterable
from pathlib import Path

# one OpenMP thread: CHOLMOD's threads on these small factorizations cost ~15x their work (set before it loads)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
# the same persistent compilation cache as tests/ (BBF_TEST_JAX_CACHE overrides it; empty switches it off)
_cache = os.environ.get("BBF_TEST_JAX_CACHE", str(Path(__file__).parent.parent / "tests" / ".jax_cache"))
if _cache:
    jax.config.update("jax_compilation_cache_dir", _cache)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

import gtsam
import pytest
from gtsam_scene import Ordering, TwoPassScene, two_pass_scene

from bbf_gtsam.keys import B, D


def _ordering(n: int, beta_key: int | None = B(0), u_keys: Iterable[int] = ()) -> gtsam.Ordering:
    """Keys in Ola's augmented order (`bbf.inference.ggn.layout`): depths, then beta, then the u's as given."""
    o = gtsam.Ordering()
    for i in range(n):
        o.push_back(D(i))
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
