"""The frozen Jacobians a graph is built on: their type, and their rows stacked per ping and over all bins.

Ola's outer loop takes J[p][t][c] (pass p, ping t, side c; (B, nf) each, `bbf.inference.loop.jacobians`) once a
round; with S0, the render they were taken at, their rows are rescaled by S/S0 as `ggn.assemble` does.
"""
import numpy as np
import scipy.sparse as sp

from bbf.inference import ggn

Jacobians = list[list[list[sp.csr_matrix]]]  # J[p][t][c]: frozen Jacobian of pass p, ping t, side c, (B, nf)


def ping_jacobian(Jt: list[sp.csr_matrix], S: np.ndarray, S0: np.ndarray | None) -> sp.csr_matrix:
    """Both sides' frozen rows of one ping (2B, nf), port first; with S0 rescaled by S/S0."""
    Jp = sp.csr_matrix(sp.vstack([Jt[0], Jt[1]]))
    if S0 is None:
        return Jp
    return sp.csr_matrix(sp.diags(ggn.jacobian_scale(S, S0)) @ Jp)


def stacked_jacobian(J: Jacobians, S: list[np.ndarray], S0: list[np.ndarray] | None) -> sp.csr_matrix:
    """All bins' frozen rows (`ping_jacobian` of every ping), passes, pings and sides in the order (n, 2, B) arrays ravel."""
    return sp.csr_matrix(sp.vstack([ping_jacobian(Jt, S[p][t], None if S0 is None else S0[p][t])
                                    for p, Jp in enumerate(J) for t, Jt in enumerate(Jp)]))
