import os
from pathlib import Path

# one OpenMP thread: CHOLMOD's threads on these small factorizations cost ~15x their work (set before it loads)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

# Persistent compilation cache: most of the suite's time is XLA compiling the renders, data terms and Jacobians, and
# the programs are the same from run to run (theta's values are compiled in as constants, and the tests' are fixed),
# so a second run loads them instead. BBF_TEST_JAX_CACHE overrides the directory; set it empty to switch the cache off.
_cache = os.environ.get("BBF_TEST_JAX_CACHE", str(Path(__file__).parent / ".jax_cache"))
if _cache:
    jax.config.update("jax_compilation_cache_dir", _cache)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
