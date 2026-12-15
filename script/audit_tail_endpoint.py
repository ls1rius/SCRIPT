"""Conditional end-time coverage with the same history for every method."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_reference_mask import contrast
from script.report_tail_trajectory import previous, sign_flip, timeline, video_interval
from script.run_tail_trajectory import read, reader, write
from script_core.tail_endpoint import allocate, readout

DESIGN = "7f7ff61840d7e343df1b244a05ce780a177ad0d72bc82fa406937cb3f15650ce"
METHODS = ("global", "endpoint", "left", "strata", "opening")


def expectation(history, options, truth):
    if truth[history].any():
        return 1.0
    return float(np.any(truth[160:][options], axis=1).mean())


def snapshots(root, spec):
    folder = ROOT / spec["snapshots"]
    path = folder / "choices.jsonl"
    assert reader.sha(path) == spec["sha"]
    _, labels = previous(read(ROOT / spec["trajectory"] / "design.json"))
    rows = []
    with path.open() as f:
        for line in f:
            x = json.loads(line)
            ticks = np.array(x["times"])
            slots = ticks // 1000
            hist, opt, ids = readout(slots, x["scores"])
            assert ids["global"].tolist() == x["methods"]["global"]
            lo, hi = labels[x["uid"]]["interval"]
            truth = (lo * 1000 <= ticks) & (ticks < hi * 1000)
            delay = int(x["stop"] - hi)
            ok = {m: int(truth[v].any()) for m, v in ids.items()}
            if delay >= 32:
                assert len(set(ok.values())) == 1
            rows.append(
                {
                    "uid": x["uid"],
                    "key": x["key"],
                    "group": x["group"],
                    "delay": delay,
                    "ok": ok,
                    "uniform": expectation(hist, opt, truth),
                    "indices": {m: v.tolist() for m, v in ids.items()},
                    "q": 16 - len(hist),
                    "changed": len(set(ids["endpoint"]) - set(ids["global"])),
                }
            )
    assert len(rows) == 1557
    stats = {}
    for g in ("jitter", "fixed"):
        sub = [
            r
            for r in rows
            if (r["group"] == "jitter") == (g == "jitter") and r["delay"] < 32
        ]
        assert len(sub) == (281 if g == "jitter" else 275)
        totals = {m: sum(r["ok"][m] for r in sub) for m in METHODS}
        tests = {
            m: contrast(sub, {"endpoint": 1, m: -1}) for m in METHODS if m != "endpoint"
        }
        stats[g] = {
            "totals": totals,
            "tests": tests,
            "uniform": sum(r["uniform"] for r in sub),
            "changed": float(np.mean([r["changed"] for r in sub])),
        }
        print(g, totals, stats[g]["uniform"], tests["global"])
    write(
        root / "snapshots.json",
        {"design": DESIGN, "at": reader.now(), "stats": stats, "rows": rows},
    )


def sample(traj, d, k, c, labels, grid):
    path = d / (k + ".npz")
    assert reader.sha(path) == read(d / (k + ".json"))["sha"]
    with np.load(path, allow_pickle=False) as f:
        times, z, uids = f["times"], f["scores"], f["uids"].tolist()
    assert uids == list(c["asks"])
    rows = []
    for j, u in enumerate(uids):
        lo, hi = labels[u]["interval"]
        a = int(hi) - 192
        slots = grid[a : a + 601]
        t = times[slots]
        truth = (lo * 1000 <= t) & (t < hi * 1000)
        assert not truth[32:, 160:].any()
        global16 = np.sort(np.argsort(-z[j], axis=1, kind="stable")[:, :16], axis=1)
        hits = {m: [] for m in METHODS}
        changed = []
        expect = []
        for lag, order in enumerate(global16):
            history, opt, ids = allocate(order, slots[lag], z[j, lag].astype(float))
            ids["global"] = order
            for m, v in ids.items():
                assert np.array_equal(v[: len(history)], history) and len(v) == 16
                hits[m].append(int(truth[lag, v].any()))
            if lag < 32:
                expect.append(expectation(history, opt, truth[lag]))
                changed.append(len(set(ids["endpoint"]) - set(order)))
        assert all(v[32:] == hits["global"][32:] for v in hits.values())
        rows.append(
            {
                "uid": u,
                "key": k,
                "group": c["group"],
                "hits": {m: v[:32] for m, v in hits.items()},
                "late": sum(hits["global"][32:]),
                "changed": changed,
                "uniform": expect,
            }
        )
    return rows


def summary(rows):
    keys = [r["key"] for r in rows]
    x = {m: np.array([r["hits"][m] for r in rows]) for m in METHODS}
    x["uniform"] = np.array([r["uniform"] for r in rows])
    tests = {}
    for m in ("global", "left", "strata", "opening", "uniform"):
        diff = x["endpoint"] - x[m]
        s = video_interval(keys, diff.mean(1) * 100)
        if m != "uniform":
            counts = {}
            for k, d in zip(keys, diff.sum(1), strict=True):
                counts[k] = counts.get(k, 0) + int(d)
            s["p"] = sign_flip(np.asarray(list(counts.values())))
        del s["per_video_sum"]
        s["by_eight_pp"] = (diff.reshape(-1, 4, 8).mean((0, 2)) * 100).tolist()
        s["all_pp"] = s["mean"] * 32 / 601
        tests[m] = s
    late = sum(r["late"] for r in rows)
    return {
        "n": len(rows),
        "tests": tests,
        "late": late,
        "totals": {m: float(v.sum()) for m, v in x.items()},
        "curves": {m: v.sum(0).tolist() for m, v in x.items()},
        "changed": float(np.mean([r["changed"] for r in rows])),
    }


def dense(root, spec, watch):
    traj = ROOT / spec["trajectory"]
    _, labels = previous(read(traj / "design.json"))
    jobs = {
        k: (part / "shards/s0", c)
        for part in sorted(traj.glob("gpu-*"))
        for k, c in read(part / "cases.json").items()
    }
    assert len(jobs) == 81
    grid = timeline(max(c["n"] for d, c in jobs.values()))
    ready = {}
    while True:
        audits = read(traj / "audited.json") if (traj / "audited.json").exists() else {}
        for k, (d, c) in jobs.items():
            if k in ready or k not in audits:
                continue
            ready[k] = sample(traj, d, k, c, labels, grid)
            print(len(ready), k, len(ready[k]), flush=True)
        if len(ready) == 81 and (traj / "report.json").exists():
            break
        if not watch:
            raise RuntimeError("trajectory pending")
        time.sleep(15)
    prior = read(traj / "report.json")
    assert prior["complete"]
    refs = {
        r["uid"]: np.unpackbits(
            np.frombuffer(bytes.fromhex(r["hits"]["global"]), dtype=np.uint8)
        )[:601]
        for r in prior["rows"]
    }
    rows = [r for k in jobs for r in ready[k]]
    assert len(rows) == len({r["uid"] for r in rows}) == 556
    for r in rows:
        ref = refs[r["uid"]]
        assert ref[:32].tolist() == r["hits"]["global"] and ref[32:].sum() == r["late"]
    stats = {
        g: summary([r for r in rows if (g == "jitter") == (r["group"] == "jitter")])
        for g in ("jitter", "fixed")
    }

    def passed(m):
        return all(
            s["tests"][m]["ci"][0] > 0 and s["tests"][m]["p"] < 0.05
            for s in stats.values()
        )

    write(
        root / "report.json",
        {
            "design": DESIGN,
            "at": reader.now(),
            "complete": True,
            "stats": stats,
            "primary": passed("global"),
            "beats_left": passed("left"),
            "rows": rows,
        },
    )
    print(passed("global"), passed("left"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["snapshots", "watch", "dense"])
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    assert reader.sha(a.out / "design.json") == DESIGN
    cfg = read(a.out / "design.json")
    if a.cmd == "snapshots":
        snapshots(a.out, cfg)
    else:
        dense(a.out, cfg, a.cmd == "watch")
