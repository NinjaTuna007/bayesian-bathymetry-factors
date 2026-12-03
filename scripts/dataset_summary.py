#!/usr/bin/env python3
r"""Summary statistics of the survey recordings: duration, pings and track length per bag, and a track figure.

Usage: python scripts/dataset_summary.py DIR [DIR ...] [--skip BAG ...] [--out runs/summary.npz] [--figure F.png]

Each DIR is a survey directory holding rosbag2 directories (``$SSS_DATA`` style: Örebro, Askö ``processed``).
Duration and the number of pings come from each bag's ``metadata.yaml`` (the sonar's ping topic, with or
without the ``/pingdsp`` prefix). The track is the ``/pingdsp/odom`` position, sampled once per second;
its length is the sum of the steps. Replayed bags repeat another bag's pings: pass them to ``--skip``
(on Örebro: 2026-07-10 18_19_06 and 18_38_44). The figure draws every bag's track per survey, to label the
survey pattern by eye.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import yaml
from rosbags.highlevel import AnyReader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PING_TOPICS = ("/pingdsp/sonar/ping", "/sonar/ping")
ODOM_TOPIC = "/pingdsp/odom"


def metadata(bag: Path) -> tuple[float, int]:
    """(duration in s, number of pings) from the bag's metadata.yaml."""
    m = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    counts = {t["topic_metadata"]["name"]: t["message_count"] for t in m["topics_with_message_count"]}
    return m["duration"]["nanoseconds"] / 1e9, next(counts[t] for t in PING_TOPICS if counts.get(t))


def track(bag: Path, every_s: float = 1.0) -> np.ndarray:
    """(m, 2) odometry positions, at most one per `every_s` seconds of record time."""
    out, last = [], -np.inf
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic == ODOM_TOPIC]
        for conn, t, raw in reader.messages(connections=conns):
            if t * 1e-9 - last < every_s:
                continue
            last = t * 1e-9
            p = reader.deserialize(raw, conn.msgtype).pose.pose.position  # pyright: ignore[reportAttributeAccessIssue]  # rosbags: object
            out.append((p.x, p.y))
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--skip", nargs="*", default=[], help="bag names to leave out (replays)")
    ap.add_argument("--out", type=Path, help="save per-bag rows and tracks (npz)")
    ap.add_argument("--figure", type=Path, help="tracks per survey directory")
    args = ap.parse_args()

    rows, tracks = [], {}
    for d in args.dirs:
        bags = sorted(p for p in d.iterdir() if (p / "metadata.yaml").exists() and p.name not in args.skip)
        tot = np.zeros(3)
        print(f"{d}: {len(bags)} bags")
        print(f"  {'bag':45s} | duration (min) | pings | track (m)")
        for b in bags:
            dur, n = metadata(b)
            xy = track(b)
            length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0
            tracks[f"{d.name}/{b.name}"] = xy
            rows.append((d.name, b.name, dur, n, length))
            tot += (dur, n, length)
            print(f"  {b.name:45s} | {dur / 60:14.1f} | {n:5d} | {length:9.0f}", flush=True)
        print(f"  {'total':45s} | {tot[0] / 60:14.1f} | {tot[1]:5.0f} | {tot[2]:9.0f}")

    if args.out:
        np.savez(args.out, survey=[r[0] for r in rows], bag=[r[1] for r in rows],
                 duration_s=[r[2] for r in rows], pings=[r[3] for r in rows], length_m=[r[4] for r in rows],
                 **{f"track/{k}": v for k, v in tracks.items()})
        print(f"wrote {args.out}")
    if args.figure:
        fig, axs = plt.subplots(1, len(args.dirs), figsize=(9 * len(args.dirs), 8), squeeze=False)
        for ax, d in zip(axs[0], args.dirs):
            for k, xy in tracks.items():
                if k.startswith(f"{d.name}/") and len(xy):
                    ax.plot(xy[:, 0], xy[:, 1], lw=0.8, label=k.split("/", 1)[1])
            ax.set_aspect("equal")
            ax.set_title(str(d))
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(args.figure, dpi=120)
        print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
