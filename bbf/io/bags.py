r"""Passes read straight from the survey's rosbag2 recordings (PingDSP 3DSS, SBG navigation).

Ported from the prototype's readers (``sss/orebro.py`` next to this repository). The .mcap
files embed their message schemas, so `rosbags` decodes them without a ROS install. Paths are
arguments; nothing here looks for the data itself.

A pass is a time window of a bag. Ping times are the sonar's header stamps mapped onto the
record clock (`bbf.io.patches.retime`), the navigation is shifted onto it by the offset fitted
between the GPS fix each ping carries and the EKF track (`nav_time_offset`), and the poses are
the EKF position (UTM, relative to a local origin) and attitude at those times. Only the
side-scan samples and the navigation are read, never the 3DSS bathymetry.
"""
import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from rosbags.highlevel import AnyReader

from bbf.io.patches import Pass, retime

PING_TOPICS = ("/pingdsp/sonar/ping", "/sonar/ping")  # the first a bag has; older recordings lack the prefix
NAV_TOPIC = "/pingdsp/sbg/ekf_nav"
EULER_TOPIC = "/pingdsp/sbg/ekf_euler"
UTM = 32633  # EPSG of the projected frame (UTM 33N)


def topic_of(bag: Path, candidates) -> str:
    """The first of the candidate topic names the bag has."""
    with AnyReader([Path(bag)]) as reader:
        have = {c.topic for c in reader.connections}
    for t in (candidates,) if isinstance(candidates, str) else candidates:
        if t in have:
            return t
    raise KeyError(f"{Path(bag).name} has none of the topics {candidates}")


def messages(bag: Path, topic) -> Iterator[tuple[int, Any]]:
    """(record time in ns, decoded message) of every message on `topic` (or the first of several names the bag has)."""
    topic = topic_of(bag, topic)
    with AnyReader([Path(bag)]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        for conn, t, raw in reader.messages(connections=conns):
            yield t, reader.deserialize(raw, conn.msgtype)


def stamp_ns(header: Any) -> int:
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def nav(bag: Path) -> dict[str, np.ndarray]:
    """EKF position (lat, lon, alt) and attitude (roll, pitch, yaw in rad, yaw clockwise from north) at the nav stamps."""
    tp, pos = [], []
    for t, m in messages(bag, NAV_TOPIC):
        tp.append(t)
        pos.append((m.latitude, m.longitude, m.altitude))
    ta, att = [], []
    for t, m in messages(bag, EULER_TOPIC):
        ta.append(t)
        att.append((m.angle.x, m.angle.y, m.angle.z))
    t_ns, p, a = np.array(tp, dtype=np.int64), np.array(pos), np.array(att)
    ta = np.array(ta, dtype=np.int64)
    tpf, taf = (t_ns - t_ns[0]).astype(float), (ta - t_ns[0]).astype(float)
    return {"t_ns": t_ns, "lat": p[:, 0], "lon": p[:, 1], "alt": p[:, 2],
            "roll": np.interp(tpf, taf, a[:, 0]), "pitch": np.interp(tpf, taf, a[:, 1]),
            "yaw": np.interp(tpf, taf, np.unwrap(a[:, 2]))}


def ping_fixes(bag: Path) -> dict[str, np.ndarray]:
    """Record time (ns) and the GPS fix (UTM x, y) every ping carries."""
    t, x, y = [], [], []
    for ts, m in messages(bag, PING_TOPICS):
        t.append(ts)
        x.append(m.ship_x_coordinate)
        y.append(m.ship_y_coordinate)
    return {"t_ns": np.asarray(t, dtype=np.int64), "x": np.asarray(x, float), "y": np.asarray(y, float)}


def sidescan(bag: Path) -> dict[str, np.ndarray]:
    """Record times, header stamps, raw port/starboard samples (n, bins), sound speed, sample rate and transmit power per ping."""
    t, st, port, stbd, sv, fs, pw = [], [], [], [], [], [], []
    for ts, m in messages(bag, PING_TOPICS):
        t.append(ts)
        st.append(stamp_ns(m.header))
        port.append(m.port_sidescan_samples)
        stbd.append(m.starboard_sidescan_samples)
        sv.append(m.sound_velocity_bulk)
        fs.append(m.sample_rate)
        pw.append(m.transmit_power)
    return {"t_ns": np.asarray(t, dtype=np.int64), "stamp_ns": np.asarray(st, dtype=np.int64),
            "port": np.stack(port), "starboard": np.stack(stbd), "sound_velocity_m_s": np.asarray(sv, float),
            "sample_rate_hz": np.asarray(fs, float), "transmit_power": np.asarray(pw, float)}


def to_utm(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    return Transformer.from_crs(4326, UTM, always_xy=True).transform(lon, lat)


def nav_time_offset(fixes: dict[str, np.ndarray], n: dict[str, np.ndarray], search_s: float = 40.0) -> float:
    """Seconds to add to ping record times to look up the navigation (negative: nav runs ahead).

    Fitted by matching the GPS fix each ping carries to the EKF track: typically about -1 s, about
    -15 s in bags whose navigation and pings were re-recorded out of step.
    """
    t0 = fixes["t_ns"][0]
    tp, tn = (fixes["t_ns"] - t0) * 1e-9, (n["t_ns"] - t0) * 1e-9
    e, nn = to_utm(n["lon"], n["lat"])
    k = fixes["x"] > 1e5  # valid fixes only
    x, y = fixes["x"][k], fixes["y"][k]

    def err(dt: float) -> float:
        de, dn = np.interp(tp[k] + dt, tn, e) - x, np.interp(tp[k] + dt, tn, nn) - y
        return float(np.median(de**2 + dn**2))

    coarse = np.arange(-search_s, search_s + 1e-9, 0.5)
    d0 = coarse[int(np.argmin([err(d) for d in coarse]))]
    fine = np.arange(d0 - 0.5, d0 + 0.5, 0.02)
    return float(fine[int(np.argmin([err(d) for d in fine]))])


def track(n: dict[str, np.ndarray], t_ns: np.ndarray, offset: float, origin) -> np.ndarray:
    """Poses (len(t_ns), 6) :math:`(x, y, z, \\phi_r, \\phi_p, \\psi)` at ping record times t_ns, x, y relative to origin."""
    t0 = t_ns[0]
    tp, tn = (t_ns - t0) * 1e-9, (n["t_ns"] - t0) * 1e-9 - offset
    e, nn = to_utm(n["lon"], n["lat"])
    cols = [e - origin[0], nn - origin[1], n["alt"], n["roll"], n["pitch"], n["yaw"]]
    poses = np.column_stack([np.interp(tp, tn, c) for c in cols])
    poses[:, 5] = (poses[:, 5] + np.pi) % (2 * np.pi) - np.pi
    return poses


def legs_near(poses: np.ndarray, t: np.ndarray, center, radius: float, min_length: float = 40.0,
              gap: float = 2.0) -> list[tuple[float, float]]:
    """Time windows (t0, t1) in which the track stays within `radius` of `center` for at least `min_length` m.

    poses: (n, 6) at times t (n,); a gap of more than `gap` s outside the circle ends a leg.
    """
    inside = np.hypot(poses[:, 0] - center[0], poses[:, 1] - center[1]) < radius
    out = []
    idx = np.flatnonzero(inside)
    if len(idx) == 0:
        return out
    cuts = np.flatnonzero(np.diff(t[idx]) > gap) + 1
    for seg in np.split(idx, cuts):
        if len(seg) < 2:
            continue
        length = np.sum(np.hypot(np.diff(poses[seg, 0]), np.diff(poses[seg, 1])))
        if length >= min_length:
            out.append((float(t[seg[0]]), float(t[seg[-1]])))
    return out


def read_passes(bag: Path, origin, center=None, radius: float = 60.0, windows=None, min_length: float = 40.0,
                every: int = 1, n=None, fixes=None) -> list[Pass]:
    """Passes of one bag: the given `windows` (s since the first ping), every leg within `radius` of `center`,
    or, with neither, the whole recording as one pass.

    Pass names are ``<bag>@<t0>-<t1>``; every: keep every `every`-th ping. y is the squared
    amplitude, as in the prototype's cache.
    """
    bag = Path(bag)
    n = nav(bag) if n is None else n
    fixes = ping_fixes(bag) if fixes is None else fixes
    off = nav_time_offset(fixes, n)
    d = sidescan(bag)
    t = (d["t_ns"] - d["t_ns"][0]) * 1e-9
    poses_all = track(n, d["t_ns"], off, origin)
    if windows is None:
        windows = [(float(t[0]), float(t[-1]) + 1.0)] if center is None else \
            legs_near(poses_all, t, center, radius, min_length)
    dr = float(np.median(d["sound_velocity_m_s"]) / (2 * np.median(d["sample_rate_hz"])))
    out = []
    for t0, t1 in windows:
        idx = np.flatnonzero((t >= t0) & (t < t1))[::every]
        if len(idx) < 2:
            continue
        tt, pp = retime(t[idx], d["stamp_ns"][idx], poses_all[idx])
        y = np.stack([d["port"][idx], d["starboard"][idx]], axis=1).astype(float) ** 2
        out.append(Pass(name=f"{bag.name}@{t0:.0f}-{t1:.0f}", poses=pp, y=y, dr=dr, t=tt,
                        power=d["transmit_power"][idx], stamp_ns=d["stamp_ns"][idx]))
    return out


def save_passes(path, passes: list[Pass]) -> None:
    """Write passes to one .npz, keyed ``<i>/<field>``, with each pass's name."""
    arrays = {}
    for i, p in enumerate(passes):
        arrays.update({f"{i}/name": np.array(p.name), f"{i}/poses": p.poses, f"{i}/y": p.y.astype(np.float32),
                       f"{i}/dr": np.array(p.dr), f"{i}/t": p.t, f"{i}/stack": np.array(p.stack),
                       f"{i}/looks": np.array(p.looks)})
        for field in ("power", "stamp_ns"):
            if getattr(p, field) is not None:
                arrays[f"{i}/{field}"] = getattr(p, field)
    np.savez(path, **arrays)


def load_passes(path) -> list[Pass]:
    """Read the passes written by `save_passes`, in order."""
    z = np.load(path)
    n = len({k.split("/", 1)[0] for k in z.files})
    out = []
    for i in range(n):
        opt = {f: z[f"{i}/{f}"] for f in ("power", "stamp_ns") if f"{i}/{f}" in z.files}
        if f"{i}/stack" in z.files:
            opt.update(stack=int(z[f"{i}/stack"]), looks=float(z[f"{i}/looks"]))
        out.append(Pass(name=str(z[f"{i}/name"]), poses=z[f"{i}/poses"], y=z[f"{i}/y"].astype(float),
                        dr=float(z[f"{i}/dr"]), t=z[f"{i}/t"], **opt))
    return out


def pick(passes: list[Pass], keys=None) -> list[Pass]:
    """The passes named by keys, in that order: an index, or a substring of exactly one name; all when keys is None."""
    if keys is None:
        return list(passes)
    out = []
    for k in keys:
        if isinstance(k, int) or str(k).lstrip("-").isdigit():
            out.append(passes[int(k)])
            continue
        hit = [p for p in passes if str(k) in p.name]
        if len(hit) != 1:
            raise KeyError(f"{k!r} matches {len(hit)} passes: {[p.name for p in hit]}")
        out.append(hit[0])
    return out


def thin(ps: Pass, every: int) -> Pass:
    """Every `every`-th ping of a pass."""
    if every <= 1:
        return ps
    sl = slice(None, None, every)
    return dataclasses.replace(ps, poses=ps.poses[sl], y=ps.y[sl], t=ps.t[sl],
                               power=None if ps.power is None else ps.power[sl],
                               stamp_ns=None if ps.stamp_ns is None else ps.stamp_ns[sl])


# Along-track correlation of speckle between neighbouring pings, measured on 2026-07-07 17_43_25
# (100 s, 7.5 cm between pings, 9-bin means): 0.43--0.74 at one ping, 0.13--0.39 at two, about zero
# from four; so 8 pings averaged hold about 3 independent looks at every range (2.6--4.4).
LOOKS_PER_PING = 0.37


def stack_pings(ps: Pass, m: int, looks_per_ping: float = LOOKS_PER_PING) -> Pass:
    r"""Pass of the means of each m consecutive pings (a short stretch of track), the last partial group dropped.

    Intensities are averaged bin by bin; the pose is the group's mean (angles on the circle), the
    time and the transmit power their means, the stamp the middle ping's. Neighbouring pings see
    overlapping footprints, so their speckle is correlated: the mean holds
    :math:`\max(1, m\,\rho)` independent looks, :math:`\rho` = `looks_per_ping` (stored as `Pass.looks`),
    not m.
    """
    if m <= 1:
        return ps
    n = ps.n_pings // m
    if n == 0:
        raise ValueError(f"{ps.name}: {ps.n_pings} pings, fewer than one group of {m}")

    def grp(a):
        return a[: n * m].reshape(n, m, *a.shape[1:])

    poses = grp(ps.poses).mean(axis=1)
    ang = grp(ps.poses[:, 3:])
    poses[:, 3:] = np.arctan2(np.sin(ang).mean(axis=1), np.cos(ang).mean(axis=1))
    return dataclasses.replace(
        ps, poses=poses, y=grp(ps.y).mean(axis=1), t=grp(ps.t).mean(axis=1),
        power=None if ps.power is None else grp(np.asarray(ps.power, float)).mean(axis=1),
        stamp_ns=None if ps.stamp_ns is None else grp(ps.stamp_ns)[:, m // 2],
        stack=ps.stack * m, looks=ps.looks * max(1.0, m * looks_per_ping), name=f"{ps.name}/s{m}")
