r"""Ola's horizon factor (`bbf.ping.horizon`) as one GTSAM factor per ping, both sides.

Each ping's rows, weights, value, gradient and per-row scores are Ola's `horizon_term` on that ping
alone. See `bbf_gtsam.depth_rows` for the construction and for how the pruned part of the gradient
is carried.
"""
import dataclasses
import gtsam
import numpy as np

from bbf.inference.objective import Problem
from bbf.ping.horizon import horizon_term

from bbf_gtsam.depth_rows import DepthRows, DepthRowsFactor, depth_graph
from bbf_gtsam.keys import LinearizationPoint


def horizon_rows(problem: Problem, p: int, t: int, d: np.ndarray) -> DepthRows:
    """`DepthRows` of ping t of pass p at depths d: one row per scored block, port's blocks first, as `horizon_term` orders them."""
    hz = problem.horizon
    if hz is None or hz.use is None:
        raise ValueError("the problem has no horizon factor, or its scored blocks are not set")
    one = dataclasses.replace(hz, use=[hz.use[p][t:t + 1]])
    value, grad, A, W, s = horizon_term(problem.mesh,
                                        d,
                                        [problem.poses[p][t:t + 1]],
                                        [problem.labels[p][t:t + 1]],
                                        problem.theta,
                                        problem.u,
                                        problem.dr,
                                        one,
                                        scores=True)
    return DepthRows(value, grad, A, W, s)


def horizon_graph(problem: Problem,
                  point: LinearizationPoint) -> tuple[gtsam.NonlinearFactorGraph, list[DepthRowsFactor]]:
    """One factor per ping (`depth_graph`) at the depths of point."""
    return depth_graph(problem, point, horizon_rows)
