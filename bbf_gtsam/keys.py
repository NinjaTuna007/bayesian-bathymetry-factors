"""GTSAM keys of the bathymetry graph (see docs/GTSAM-PORT.md, "Variables"), and the point a graph is built at."""
from dataclasses import dataclass

import gtsam
import numpy as np


POSE_DIM = 6  # a pose's components (x, y, z, roll, pitch, yaw), as Ola's `bbf.ping.geometry.pose_frame` reads them


def D(i: int) -> int:
    """Depth of vertex i (Vector1)."""
    return gtsam.symbol("d", i)


def R(i: int) -> int:
    """Log reflectivity xi of vertex i (Vector1)."""
    return gtsam.symbol("r", i)


def B(i: int = 0) -> int:
    """Trend coefficients beta (Vector3, or Vector1 for a constant mean)."""
    return gtsam.symbol("b", i)


def U(k: int) -> int:
    """Log gain u = log kappa of ping-side k = 2 t + c (Vector1)."""
    return gtsam.symbol("u", k)


@dataclass(frozen=True)
class LinearizationPoint:
    """The point a graph is built at: depths d, field xi, and u_start.

    u_start: the log-gain modes Ola's evaluation at this point started from (None: cold)

    Frozen: `PingContext.data_term_at` caches on (d, xi) and trusts u_start, so a new point is a new object.
    """
    d: np.ndarray
    xi: np.ndarray | None = None
    u_start: list[np.ndarray] | None = None
