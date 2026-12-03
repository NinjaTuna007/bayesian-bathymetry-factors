"""The frozen Jacobians a graph is built on: their type, and their rows stacked per ping and over all bins.

Ola's outer loop takes J[p][t][c] (pass p, ping t, side c; (B, n) each, `bbf.inference.loop.jacobians`) once a
round and again after every accepted step (`relin`).
"""
import scipy.sparse as sp

Jacobians = list[list[list[sp.csr_matrix]]]  # J[p][t][c]: frozen Jacobian of pass p, ping t, side c, (B, n)


def ping_jacobian(Jt: list[sp.csr_matrix]) -> sp.csr_matrix:
    """Both sides' frozen rows of one ping (2B, n), port first."""
    return sp.csr_matrix(sp.vstack([Jt[0], Jt[1]]))


def stacked_jacobian(J: Jacobians) -> sp.csr_matrix:
    """All bins' frozen rows (`ping_jacobian` of every ping), passes, pings and sides in the order (n, 2, B) arrays ravel."""
    return sp.csr_matrix(sp.vstack([ping_jacobian(Jt) for Jp in J for Jt in Jp]))
