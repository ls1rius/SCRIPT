"""Estimate required packet budgets for bit-perfect retention at every prefix."""

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_rgb import frames, jobs, read, reader, write
from script.report_twin_capacity_order import interval, normalized
from script_core.early_memory import demand
from script_core.lossless_prefix import BUDGET, CODECS, bounds, lengths

DESIGN = "9bf953e0795a88ab30f338d70bfd2ce5291ef5d39809791b2ea2e4ea85bf0576"


def run_one(args):
    cv2.setNumThreads(1)
    task, trace = args
    uid, path, sha, end, c, _, group = task
    assert trace["sha"] == sha
    if group in ("dev", "replica"):
        stream = np.load(
            path.parents[2] / "frames" / (uid + ".npy"),
            mmap_mode="r",
            allow_pickle=False,
        )
    else:
        assert reader.sha(path) == sha
        stream = (rgb for _, rgb in frames(path, end))
    known = dict(zip(c["ordinals"], trace["rgb"], strict=True))
    sizes = {}
    history = []
    for n, x in enumerate(stream, 1):
        ids = tuple(sorted(demand(n)))
        history.append(ids)
        if n - 1 in ids:
            sizes[n - 1] = lengths(x)
            if n - 1 in known:
                assert hashlib.sha256(x).hexdigest() == known[n - 1]
    assert n == trace["n"] == c["n"]
    out = [c["ordinals"][i] for i in c["arms"]["EN"]]
    assert set(out) <= known.keys()
    req, fb = bounds(history, sizes, out)
    return {
        "uid": uid,
        "group": group,
        "n": n,
        "sizes": sizes,
        "need": req,
        "fallback": fb,
    }


def summarize(rows, cases):
    keys = [k[:-1] for k in rows if k.endswith("_A")]
    stems = [normalized(cases[u + "A"]) for u in keys]
    assert len(keys) == 350 and len(set(stems)) == 329
    result = {}
    mixed = {}
    for c in CODECS:
        for k in ["pooled", "fixed", "final"]:
            u = [max(rows[id + b]["need"][c][k] for b in "AB") for id in keys]
            name = c + "_" + k
            mixed[name] = np.array(u) <= BUDGET
            result[name] = {
                "pairs": int(sum(mixed[name])),
                "required": np.quantile(
                    u, [0.5, 0.9, 0.95, 1], method="inverted_cdf"
                ).tolist(),
            }
    result["improvement"] = interval(
        stems, mixed["residual_pooled"].astype(int) - mixed["plain_pooled"]
    )
    return result


def run(root, threads):
    assert reader.sha(root / "design.json") == DESIGN
    s = read(root / "design.json")
    p = ROOT / s["replay"]
    assert reader.sha(p / "report.json") == s["sha"]
    trace = read(p / "report.json")
    tasks, cases = jobs(p)
    rows = {}
    with ProcessPoolExecutor(threads) as pool:
        for r in pool.map(run_one, ((t, trace["rows"][t[0]]) for t in tasks)):
            rows[r["uid"]] = r
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    stats = summarize(rows, cases)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "stats": stats,
            "rows": rows,
            "complete": True,
        },
    )
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    run(a.out.resolve(), a.workers)
