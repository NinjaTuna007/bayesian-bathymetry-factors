#!/usr/bin/env python3
r"""The 3DSS reference: the PingDSP bathymetry points of every pass in the world frame, with pass and ping.

Usage: python scripts/reference_3dss.py PASSES.npz [--every 2] [--data DIR] [--out runs/day0707_3dss.npz]

Evaluation only: inference never reads these points. For each pass of PASSES (`infer.py`'s passes file) the
bag ``<data>/<bag>`` is read on the sonar's bathymetry topic; a message belongs to the ping with the same
header stamp, and its points (sonar frame) are moved to the world frame by that ping's pose
(`bbf.ping.pose_frame`). Every `every`-th ping is kept; `--filtered` reads the sonar's filtered bathymetry topic. Writes ``xyz`` (m, 3), ``pass`` (m,) and ``ping`` (m,)
(row of the pass), plus the pass names. ``xyz`` with ``--every 2`` is the earlier
``runs/day0707_3dss_points.npy``.
"""
import argparse
import os
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from rosbags.highlevel import AnyReader

from bbf import ping as P

jax.config.update("jax_enable_x64", True)

BATHY_TOPICS = ("/pingdsp/sonar/bathymetry", "/sonar/bathymetry")
FILTERED_TOPICS = ("/pingdsp/sonar/bathymetry_filtered", "/sonar/bathymetry_filtered")
_PC2 = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}


def pointcloud(m) -> np.ndarray:
    """Structured array of a sensor_msgs/PointCloud2."""
    dt = np.dtype({"names": [f.name for f in m.fields], "formats": [_PC2[f.datatype] for f in m.fields],
                   "offsets": [f.offset for f in m.fields], "itemsize": m.point_step})
    return np.frombuffer(bytes(m.data), dt, m.width * m.height)


def bathymetry(bag: Path, topics=BATHY_TOPICS):
    """(header stamp in ns, (k, 3) points in the sonar frame) of every bathymetry message of the bag."""
    with AnyReader([bag]) as reader:
        have = {c.topic for c in reader.connections}
        topic = next(t for t in topics if t in have)
        conns = [c for c in reader.connections if c.topic == topic]
        for conn, _, raw in reader.messages(connections=conns):
            m: Any = reader.deserialize(raw, conn.msgtype)  # a sensor_msgs/PointCloud2; rosbags types it as object
            c = pointcloud(m)
            yield m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec, \
                np.column_stack([c[f] for f in "xyz"]).astype(float)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("passes", type=Path)
    ap.add_argument("--every", type=int, default=2, help="keep every n-th ping")
    ap.add_argument("--data", type=Path, help="survey data directory (default $SSS_DATA)")
    ap.add_argument("--filtered", action="store_true", help="the sonar's filtered bathymetry topic instead of the raw one")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = args.data or (Path(os.environ["SSS_DATA"]) if "SSS_DATA" in os.environ else None)
    if data is None:
        ap.error("give --data or set $SSS_DATA")

    z = np.load(args.passes)
    n = len({k.split("/", 1)[0] for k in z.files})
    xyz, pas, png, names = [], [], [], []
    for i in range(n):
        name, poses, stamps = str(z[f"{i}/name"]), z[f"{i}/poses"], z[f"{i}/stamp_ns"]
        names.append(name)
        t0 = time.time()
        row = {int(s): j for j, s in enumerate(stamps) if j % args.every == 0}
        fr = jax.vmap(P.pose_frame)(jnp.asarray(poses))
        s, R = np.asarray(fr[0]), np.asarray(fr[1])
        k = 0
        for stamp, pts in bathymetry(data / name.split("@")[0], FILTERED_TOPICS if args.filtered else BATHY_TOPICS):
            j = row.get(stamp)
            if j is None:
                continue
            xyz.append(s[j] + pts @ R[j].T)
            pas.append(np.full(len(pts), i, np.int16))
            png.append(np.full(len(pts), j, np.int32))
            k += 1
        print(f"{name}: {k} of {len(row)} pings matched, {time.time() - t0:.0f} s", flush=True)
    xyz = np.concatenate(xyz)
    np.savez(args.out, xyz=xyz, **{"pass": np.concatenate(pas)}, ping=np.concatenate(png), names=np.array(names))  # pyright: ignore[reportArgumentType]  # stub: **kw vs allow_pickle
    print(f"wrote {args.out}: {len(xyz)} points")


if __name__ == "__main__":
    main()
