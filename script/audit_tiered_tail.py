"""Causal selection from checked per-arrival codes. Query scores are ephemeral."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_tail_trajectory import (
    BASE,
    LIMIT,
    read,
    reader,
    sign_flip,
    video_interval,
    write,
)
from script_core.equal_bytes import SMALL
from script_core.tiered_tail import tiered


def timeline(levels, n):
    old = set()
    grid = []
    for i in range(n):
        sites = tiered(i + 1, levels)
        current = set(sites)
        assert (
            current - old == {i}
            and sorted(current) == sites
            and len(sites) == min(i + 1, 192)
        )
        old = current
        if i >= 191:
            grid.append(sites)
    return np.asarray(grid, dtype=np.int32)


def evaluate(sites, values, lo, hi):
    assert sites.shape == (601, 192) and np.array_equal(
        sites[:, -1], hi - 1 + np.arange(601)
    )
    inside = (sites >= lo) & (sites < hi)
    available = inside.any(1)
    assert not np.any(available[1:] & ~available[:-1])
    chosen = np.argsort(-values[sites], axis=1, kind="stable")[:, :16]
    return available, np.take_along_axis(inside, chosen, axis=1).any(1)


def summarize(curves, keys):
    table = {}
    masks = {
        "all": (0, 601),
        "early": (0, 8),
        "short": (8, 32),
        "middle": (32, 88),
        "late": (88, 601),
        "end": (600, 601),
    }
    for name, z in curves.items():
        z = np.asarray(z, dtype=np.int32)
        life = z[:, 0].sum(1)
        counts = np.bincount(life, minlength=602)
        table[name] = {
            "peak_loss": [int(counts[:601].argmax()), int(counts[:601].max())],
            "never_lost": int(counts[601]),
        }
        for window, (a, b) in masks.items():
            table[name][window] = (100 * z[:, :, a:b].mean(axis=(0, 2))).tolist()
        for h in (30, 120, 300):
            table[name][str(h)] = (
                100
                * np.average(z, axis=2, weights=2.0 ** (-np.arange(601) / h)).mean(0)
            ).tolist()
    tests = {}
    delta = np.array(curves["tier"], dtype=int) - np.array(curves["W32"], dtype=int)
    for name, (a, b) in masks.items():
        tests[name] = {}
        for i, m in enumerate(["storage", "read"]):
            dif = delta[:, i, a:b].sum(1)
            iv = video_interval(keys, 100 * dif / (b - a))
            del iv["per_video_sum"]
            if name == "all":
                sums = defaultdict(int)
                for k, v in zip(keys, dif, strict=True):
                    sums[k] += int(v)
                iv["p"] = sign_flip(np.asarray(list(sums.values())))
            tests[name][m] = iv
    return {"rates_storage_read": table, "tier_vs_W32": tests}


def run(out):
    cfg = read(out / "design.json")
    root = ROOT / cfg["source"]
    source = read(ROOT / read(root / "design.json")["input"] / "design.json")
    labels = {r["uid"]: r for r in read(ROOT / source["labels"])["rows"]}
    rows = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    parts = sorted(root.glob("gpu-*"))
    maximum = max(c["n"] for p in parts for c in read(p / "cases.json").values())
    grids = {k: timeline(tuple(v), maximum) for k, v in cfg["methods"].items()}
    curves = {m: [] for m in grids}
    peaks = {m: 0 for m in grids}
    uids = []
    keys = []
    for part in parts:
        for k, c in read(part / "cases.json").items():
            path = part / "shards/s0" / (k + ".npz")
            assert reader.sha(path) == read(path.with_suffix(".json"))["sha"]
            with np.load(path, allow_pickle=False) as f:
                t, x, l, q, u = (
                    f["times"],
                    f["keys"].astype(float),
                    f["lengths"],
                    f["queries"],
                    f["uids"],
                )
            n = c["n"]
            assert (
                np.array_equal(t // 1000, np.arange(n))
                and l.max() <= SMALL
                and l.min() > 0
            )
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            for m, g in grids.items():
                peak = int(BASE + l[g[: n - 191]].sum(1).max())
                assert peak <= LIMIT
                peaks[m] = max(peak, peaks[m])
            for uid, query in zip(u.tolist(), q, strict=True):
                assert k == rows[uid]["key"] == labels[uid]["key"]
                lo, hi = map(int, labels[uid]["interval"])
                assert hi == c["asks"][uid]["end"] and 192 <= hi <= n - 600
                # Cache the scalar dot product of each arrival for replay only.
                values = x @ query
                for m, g in grids.items():
                    curves[m].append(
                        evaluate(g[hi - 192 : hi - 192 + 601], values, lo, hi)
                    )
                uids.append(uid)
                keys.append(k)
    assert len(keys) == len(set(uids)) == len(rows) == 556 and len(set(keys)) == 81
    checks = {}
    for i, m in enumerate(["available", "global"]):
        ref = np.array(
            [
                np.unpackbits(
                    np.frombuffer(bytes.fromhex(rows[u]["hits"][m]), dtype=np.uint8)
                )[:601]
                for u in uids
            ]
        )
        checks[m] = int(np.sum(np.asarray(curves["W32"])[:, i] != ref))
    np.savez_compressed(out / "curves.npz", uids=uids, keys=keys, **curves)
    data = {
        "at": reader.now(),
        "sha": reader.sha(out / "curves.npz"),
        "peak_bytes": peaks,
        "reference_mismatch": checks,
        "n": len(uids),
        **summarize(curves, keys),
    }
    write(out / "report.json", data)
    print(peaks, checks, data["tier_vs_W32"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
