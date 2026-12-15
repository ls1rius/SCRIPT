"""Aggregate whole-video paired outcomes. Uncertainty is clustered by source video."""

import json
from collections import defaultdict

import numpy as np


def read(path):
    return json.loads(path.read_text())


def compare(a, b, rows):
    wins = losses = 0
    cluster = defaultdict(lambda: [0, 0])
    for r in rows:
        if a not in r["ok"] or b not in r["ok"]:
            continue
        delta = int(r["ok"][a]) - int(r["ok"][b])
        wins += delta > 0
        losses += delta < 0
        d = cluster[r["key"]]
        d[0] += delta
        d[1] += 1
    n = sum(x[1] for x in cluster.values())
    ci = None
    if len(cluster) >= 10:
        d = np.array(list(cluster.values()), dtype=np.int64)
        rng = np.random.default_rng(1213)
        draws = rng.integers(len(d), size=(10000, len(d)))
        totals = d[draws].sum(axis=1)
        ci = np.quantile(totals[:, 0] * 100 / totals[:, 1], [0.025, 0.975]).tolist()
    return {
        "arm": a,
        "ref": b,
        "n": n,
        "gains": wins,
        "losses": losses,
        "net": wins - losses,
        "videos": len(cluster),
        "video_bootstrap_95pp": ci,
    }


def report(roots):
    if not roots:
        raise ValueError("no reports")
    rows = []
    arms, comparisons = [], []
    ids = set()
    videos = set()
    total_s = 0.0
    for root in roots:
        plan = read(root / "protocol.json")
        assert plan["method"] == "lvbench-online-v1"
        for arm in plan["arms"]:
            if arm not in arms:
                arms.append(arm)
        for comparison in [plan["primary"], *plan["secondary"]]:
            if comparison not in comparisons:
                comparisons.append(comparison)
        assert not videos.intersection(plan["keys"])
        videos.update(plan["keys"])
        gold = read(root / "evaluation.json")
        assert len(gold) == plan["questions"]
        for key in plan["keys"]:
            total_s += read(root / "states" / key / "metadata.json")["seconds"]
        for uid, q in gold.items():
            assert uid not in ids
            ids.add(uid)
            res = read(root / "shards/s0" / f"{uid}.json")
            bounds = q["bounds"]
            expected = set(plan["arms"])
            if q["video"] not in plan.get("nested_keys", []):
                expected.discard("nested")
            if not bounds:
                expected.remove("ref16")
            assert set(res) == expected
            ok = {}
            hits = {}
            for arm, v in res.items():
                assert len(v["raw"]) == 4 and np.isfinite(v["raw"]).all()
                assert len(v["times"]) == (0 if arm == "text" else 16)
                assert v["image_tokens"] == 84 * len(v["times"])
                ok[arm] = "ABCD"[np.argmax(v["raw"])] == q["answer"]
                if bounds and arm != "text":
                    hits[arm] = any(bounds[0] <= s < bounds[1] for s in v["times"])
            assert res["raw16"]["times"] == res["compressed"]["times"]
            rows.append(
                {
                    "key": q["video"],
                    "uid": uid,
                    "ok": ok,
                    "hits": hits,
                    "bounds": bounds,
                    "types": q["types"],
                }
            )

    def summary(group):
        metrics = {}
        for arm in arms:
            valid = [r for r in group if arm in r["ok"]]
            measured = [r for r in valid if arm in r["hits"]]
            metrics[arm] = {
                "correct": sum(r["ok"][arm] for r in valid),
                "n": len(valid),
                "hit": sum(r["hits"][arm] for r in measured),
                "localized": len(measured),
            }
        return {
            "n": len(group),
            "metrics": metrics,
            "comparisons": [compare(a, b, group) for a, b in comparisons],
        }

    short = [r for r in rows if r["bounds"] and r["bounds"][1] - r["bounds"][0] <= 60]
    return {
        "complete": True,
        "videos": len(videos),
        "hours": total_s / 3600,
        "all": summary(rows),
        "short_60s": summary(short),
    }
