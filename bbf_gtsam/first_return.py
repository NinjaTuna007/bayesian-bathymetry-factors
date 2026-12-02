r"""Ola's first-return factor (`bbf.ping.first_return`) as one GTSAM factor per ping, both sides.

Each ping's rows, weights, value, gradient and per-row scores are Ola's `first_return_term` on that
ping alone, with the whole problem's :math:`r_\text{max}` kept (`FirstReturn.r_max_fixed`) so the
uniform outlier density is the problem's. See `bbf_gtsam.depth_rows` for the construction and for
how the pruned part of the gradient is carried.
"""
import dataclasses
import gtsam
import numpy as np

from bbf.inference.objective import Problem
from bbf.ping.first_return import first_return_term

from bbf_gtsam.depth_rows import DepthRows, DepthRowsFactor, depth_graph
from bbf_gtsam.keys import LinearizationPoint


def first_return_rows(problem: Problem, p: int, t: int, d: np.ndarray) -> DepthRows:
    """`DepthRows` of ping t of pass p at depths d: one row per side with a first echo on the mesh, port first."""
    fr = problem.first_return
    if fr is None:
        raise ValueError("the problem has no first-return factor")
    one = dataclasses.replace(fr, r0=[np.asarray(fr.r0[p])[t:t + 1]], r_max_fixed=fr.r_max)
    value, grad, A, W, s = first_return_term(problem.mesh, d, [problem.poses[p][t:t + 1]], one, scores=True)
    return DepthRows(value, grad, A, W, s)


def first_return_graph(problem: Problem,
                       point: LinearizationPoint) -> tuple[gtsam.NonlinearFactorGraph, list[DepthRowsFactor]]:
    """One factor per ping (`depth_graph`) at the depths of point."""
    return depth_graph(problem, point, first_return_rows)
