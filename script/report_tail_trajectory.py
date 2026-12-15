"""Check dense trajectory traces and evaluate matched temporal readouts by video."""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_readers import sign_flip
from script.run_tail_trajectory import DESIGN, read, reader, write
from script_core.online_retention import spread
from script_core.order_cross import video_interval
from script_core.pooled_key8 import BASE, DIM, LIMIT
from script_core.tail_trajectory import hit_curves


def timeline(maximum):
    return np.asarray(
        [spread(n - 32, 160) + list(range(n - 32, n)) for n in range(192, maximum + 1)],
        dtype=np.int32,
    )


def previous(spec):
    folder = ROOT / spec["previous"]
    assert reader.sha(folder / "choices.jsonl") == spec["previous_sha"]
    lookup = defaultdict(list)
    with (folder / "choices.jsonl").open() as f:
        for line in f:
            d = json.loads(line)
            lookup[d["uid"]].append(d)
    cfg = read(ROOT / spec["input"] / "design.json")
    return lookup, {r["uid"]: r for r in read(ROOT / cfg["labels"])["rows"]}


def verify_video(d, k, c, grid, lookup, labels):
    ref = read(Path(c["source"]) / "shards/s0" / (k + ".json"))
    data = read(d / (k + ".json"))
    path = d / (k + ".npz")
    assert reader.sha(path) == data["sha"]
    with np.load(path, allow_pickle=False) as f:
        t, x, s, l, z, q, uids = [
            f[m]
            for m in ("times", "keys", "sizes", "lengths", "scores", "queries", "uids")
        ]
    n = c["n"]
    assert n == data["n"] and list(uids) == list(c["asks"])
    assert (
        x.shape == (n, DIM)
        and x.dtype == np.int8
        and np.all(np.abs(x.astype(int)).max(1) == 127)
    )
    assert (
        q.shape == (len(uids), DIM)
        and np.max(np.abs(np.linalg.norm(q, axis=1) - 1)) < 1e-5
    )
    assert z.shape == (len(uids), 601, 192) and np.array_equal(t // 1000, np.arange(n))
    assert int(s.max()) == data["peak_bytes"] <= LIMIT and np.all(l > DIM + 8)
    assert np.array_equal(s[:191], BASE + np.cumsum(l[:191]))
    assert np.array_equal(s[191:], BASE + l[grid[: n - 191]].sum(1))
    assert ref["hashes"].keys() == data["hashes"].keys()
    audit = {
        "hash_matches": sum(
            ref["hashes"][name] == v for name, v in data["hashes"].items()
        ),
        "hash_total": len(ref["hashes"]),
        "peak_bytes": int(s.max()),
        "score_delta": 0.0,
        "recomputed_delta": 0.0,
        "prior_questions": 0,
        "same_top16": 0,
        "same_adaptive": 0,
        "same_hits": 0,
    }
    # Recalculate from individual logged arrivals on CPU. Use only resident keys.
    unit = x.astype(float)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    rows = []
    for j, uid in enumerate(uids.tolist()):
        lab = labels[uid]
        lo, hi = lab["interval"]
        assert lab["key"] == k and int(hi) == hi == c["asks"][uid]["end"]
        slots = grid[int(hi) - 192 : int(hi) - 192 + 601]
        assert len(slots) == 601
        ticks = t[slots]
        err = float(np.abs((unit @ q[j])[slots] - z[j]).max())
        audit["recomputed_delta"] = max(err, audit["recomputed_delta"])
        if err > 1e-5:
            raise ValueError((k, uid, err))
        hits, ids = hit_curves(ticks, z[j], lo * 1000, hi * 1000)
        assert np.all(hits["available"][:32]) and not hits["recent"][32:].any()
        assert np.all(hits["adaptive"][32:] <= hits["global"][32:])
        assert np.array_equal(hits["adaptive"][32:], hits["matched"][32:])
        probes = []
        for source in lookup[uid]:
            i = int(source["stop"] - hi)
            assert ticks[i].tolist() == source["times"]
            assert source["hash"] == ref["hashes"][str(source["stop"]) + ".bin"]
            audit["score_delta"] = max(
                audit["score_delta"], float(np.abs(z[j, i] - source["scores"]).max())
            )
            audit["prior_questions"] += 1
            for m in ("global", "adaptive"):
                audit["same_top16" if m == "global" else "same_adaptive"] += int(
                    ids[m][i].tolist() == source["methods"][m]
                )
            audit["same_hits"] += int(
                all(
                    bool(hits[m][i])
                    == any(lo <= ticks[i, p] / 1000 < hi for p in source["methods"][m])
                    for m in ("global", "adaptive", "matched", "mixed")
                )
            )
            probes.append(i)
        assert len(probes) in (2, 3)
        rows.append(
            {
                "uid": uid,
                "key": k,
                "group": c["group"],
                "probes": probes,
                "hits": {m: np.packbits(a).tobytes().hex() for m, a in hits.items()},
            }
        )
    return {"audit": audit, "rows": rows, "sha": data["sha"]}


def summarize(rows):
    keys = [r["key"] for r in rows]
    hits = {
        m: np.array(
            [
                np.unpackbits(
                    np.frombuffer(bytes.fromhex(r["hits"][m]), dtype=np.uint8)
                )[:601]
                for r in rows
            ],
            dtype=np.int32,
        )
        for m in rows[0]["hits"]
    }
    masks = {
        "all": (0, 601),
        "early": (0, 32),
        "middle": (32, 64),
        "late": (64, 601),
        "rest": (32, 601),
    }
    by_time = {}
    for tag, (start, end) in masks.items():
        totals = {k: int(v[:, start:end].sum()) for k, v in hits.items()}
        dif = (hits["adaptive"] - hits["global"])[:, start:end].sum(1)
        cluster = defaultdict(int)
        for key, v in zip(keys, dif, strict=True):
            cluster[key] += int(v)
        test = video_interval(keys, 100 * dif / (end - start))
        del test["per_video_sum"]
        test["p"] = sign_flip(np.array(list(cluster.values())))
        by_time[tag] = {"totals": totals, "n": len(rows) * (end - start), "test": test}
    early = by_time["early"]["test"]["mean"]
    rest = by_time["rest"]["test"]["mean"]
    cross = -rest / (early - rest) if early > 0 > rest else None
    weights = {str(h): 2.0 ** (-np.arange(601) / h) for h in (30, 120, 300)}
    changes = hits["adaptive"] - hits["global"]
    other = {h: np.average(changes, axis=1, weights=w) for h, w in weights.items()}
    other["prior"] = np.array(
        [changes[i, r["probes"]].mean() for i, r in enumerate(rows)]
    )
    details = {}
    for key, v in other.items():
        interval = video_interval(keys, 100 * v)
        del interval["per_video_sum"]
        details[key] = interval
    return {
        "n": len(rows),
        "videos": len(set(keys)),
        "curves": {k: v.sum(0).tolist() for k, v in hits.items()},
        "by_time": by_time,
        "break_even": cross,
        "weighted": details,
        "reentry": {
            k: int(
                (
                    (np.diff(v, axis=1) > 0)
                    & (np.maximum.accumulate(v, axis=1)[:, :-1] > 0)
                )
                .any(1)
                .sum()
            )
            for k, v in hits.items()
        },
    }


def run(root, watch):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    lookup, labels = previous(spec)
    jobs = {}
    parts = [root / f"gpu-{i}" for i in range(3)]
    for part in parts:
        reader.clean.verify(part)
        assert reader.sha(part / "design.json") == DESIGN
        for k, c in read(part / "cases.json").items():
            assert k not in jobs
            jobs[k] = (part / "shards/s0", c)
    assert len(jobs) == 81
    grid = timeline(max(c["n"] for d, c in jobs.values()))
    ready = {}
    while True:
        states = [read(part / "control/queue_status.json")["state"] for part in parts]
        if "failed" in states:
            raise RuntimeError(states)
        for k, (d, c) in jobs.items():
            if k in ready or not (d / (k + ".json")).exists():
                continue
            ready[k] = verify_video(d, k, c, grid, lookup, labels)
            print(len(ready), k, ready[k]["audit"], flush=True)
            write(
                root / "audited.json",
                {key: item["audit"] for key, item in ready.items()},
            )
        if all(x == "complete" for x in states):
            assert len(ready) == 81
            break
        if not watch:
            raise RuntimeError(states)
        time.sleep(15)
    rows = [r for k in jobs for r in ready[k]["rows"]]
    assert len(rows) == len({r["uid"] for r in rows}) == 556
    checks = {}
    for field in ready[next(iter(jobs))]["audit"]:
        reduce = max if field.endswith("delta") or field == "peak_bytes" else sum
        checks[field] = reduce(v["audit"][field] for v in ready.values())
    assert checks["prior_questions"] == 1557
    stats = {"all": summarize(rows)}
    for g in ("jitter", "fixed"):
        stats[g] = summarize(
            [r for r in rows if (r["group"] == "jitter") == (g == "jitter")]
        )
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "audit": checks,
            "design": DESIGN,
            "stats": stats,
            "rows": rows,
        },
    )
    print(checks, stats["all"]["by_time"]["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    run(args.out, args.watch)
