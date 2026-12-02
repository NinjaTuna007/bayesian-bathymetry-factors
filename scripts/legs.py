#!/usr/bin/env python3
r"""Read passes straight from the survey bags and save them for inference.

Usage: python scripts/legs.py BAG [BAG ...] --origin E0 N0 [--center X Y [--radius 60] [--min-length 40]]
                              [--every 1] [--stack 1] [--windows T0 T1 ...] [--data DIR] [--out runs/legs.npz]

BAG names a rosbag2 directory under the data directory (``--data``, else ``$SSS_DATA``). By default each
bag is one pass: the whole recording. With ``--center``, every leg whose track stays within
``--radius`` m of it (in the local frame: UTM minus ``--origin``) for at least ``--min-length`` m becomes
a pass instead; with ``--windows``, the given time windows of one bag. Passes are named
``<bag>@<t0>-<t1>`` (s since the bag's first ping). Only side-scan samples and navigation are read (`bbf.io.bags`). The passes are written with
`bbf.io.save_passes`, the file the inference scripts take.

Pass each survey once: replayed bags repeat another bag's pings (on the Örebro survey the 2026-07-10
bags 18_19_06 and 18_38_44 replay 2026-07-07 17_43_25 and 18_18_41).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np

from bbf.io import read_passes, save_passes, stack_pings


def data_dir(arg: Path | None) -> Path:
    """The survey data directory: the argument, else $SSS_DATA."""
    if arg is not None:
        return arg
    env = os.environ.get("SSS_DATA")
    if not env:
        raise SystemExit("no data directory: pass --data or set SSS_DATA (e.g. in .env)")
    return Path(env)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("bags", nargs="+")
    ap.add_argument("--origin", type=float, nargs=2, required=True, metavar=("E0", "N0"))
    ap.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"), help="only the legs near this point")
    ap.add_argument("--radius", type=float, default=60.0)
    ap.add_argument("--min-length", type=float, default=40.0)
    ap.add_argument("--every", type=int, default=1, help="keep every n-th ping")
    ap.add_argument("--stack", type=int, default=1,
                    help="average each m consecutive pings (bbf.io.stack_pings) instead of dropping them")
    ap.add_argument("--windows", type=float, nargs="+", metavar="T",
                    help="explicit windows t0 t1 [t0 t1 ...] (s since the first ping) instead of the legs; one bag")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/legs.npz"))
    args = ap.parse_args()
    root = data_dir(args.data)
    windows = None
    if args.windows is not None:
        if len(args.bags) != 1 or len(args.windows) % 2:
            raise SystemExit("--windows takes pairs t0 t1 and one bag")
        windows = list(zip(args.windows[::2], args.windows[1::2]))
    passes = []
    for name in args.bags:
        t0 = time.time()
        ps = read_passes(root / name, args.origin, center=args.center, radius=args.radius,
                         min_length=args.min_length, every=args.every, windows=windows)
        ps = [stack_pings(p, args.stack) for p in ps]
        for p in ps:
            d = p.poses[-1, :2] - p.poses[0, :2]
            hdg = (np.degrees(np.arctan2(d[0], d[1])) + 360) % 360
            near = "" if args.center is None else \
                f", nearest {np.hypot(*(p.poses[:, :2] - args.center).T).min():.1f} m from the center"
            print(f"{p.name}: {p.n_pings} pings, heading {hdg:.0f} deg{near}")
        print(f"{name}: {len(ps)} legs in {time.time() - t0:.0f}s", flush=True)
        passes += ps
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_passes(args.out, passes)
    print(f"wrote {args.out}: {len(passes)} passes, {sum(p.n_pings for p in passes)} pings")


if __name__ == "__main__":
    main()
