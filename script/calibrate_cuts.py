"""Fit one TV threshold on development stream joins without using evidence times."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write
from script_core.causal_cuts import distances, segments, signature


def extract(source, dest):
    digests = read(source / "frozen_hashes.json")
    assert reader.sha(source / "pilot.json") == digests["pilot.json"]
    ids = read(source / "pilot.json")
    hist = {}
    for uid in ids:
        for branch in "AB":
            name = uid + "_" + branch
            rel = "frames/" + name + ".npy"
            if reader.sha(source / rel) != digests[rel]:
                raise ValueError(rel)
            hist[name] = np.stack(
                [
                    signature(x)
                    for x in np.load(source / rel, mmap_mode="r", allow_pickle=False)
                ]
            )
    np.savez(dest, **hist)
    return ids, hist


def calibrate(ids, hist):
    offsets = set(np.cumsum([len(hist[u + "_A"]) for u in ids[:-1]]).tolist())
    counts = {i: [0, 0, 0] for i in range(5, 100, 5)}
    for side in "AB":
        h = np.concatenate([hist[u + "_" + side] for u in ids])
        d = distances(h[:-1], h[1:])
        for i, c in counts.items():
            s = segments(np.flatnonzero(d >= i / 100) + 1, len(h))
            cuts = set(np.cumsum(s[:-1]).tolist())
            c[0] += len(cuts & offsets)
            c[1] += len(cuts)
            c[2] += len(offsets)
    rows = [
        {
            "threshold": i / 100,
            "correct": a,
            "detected": b,
            "possible": c,
            "f1": 2 * a / (b + c),
        }
        for i, (a, b, c) in counts.items()
    ]
    return {"fit": max(rows, key=lambda x: (x["f1"], x["threshold"])), "grid": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ids, hist = extract(args.source, args.out.with_suffix(".npz"))
    if len(ids) != 120:
        raise ValueError("calibrate only on the 120 development pairs")
    result = calibrate(ids, hist)
    write(args.out, result)
    print(result["fit"])
