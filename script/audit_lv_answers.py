"""Independently check LVBench sealed query assignments and completed QA reports."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_bytes())


def check(root, assignments_only=False):
    d = root / "7b"
    cfg = read(root / "design.json")
    linked = "linked" in cfg
    arms = "LMXU" if linked else "NKS"
    ref = (
        ROOT
        / (cfg["linked"] if linked else cfg["history"])
        / ("report.json" if linked else "nearest.json")
    )
    fields = {"N": "nearest", "S": "shift"}
    rows = {r["uid"]: r for r in read(ref)["rows"]}
    labels = {
        r["uid"]: r["interval"]
        for r in read(
            ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
        )["rows"]
        if not r["clock"]
    }
    jobs = read(d / "queries.json")
    candidates = read(d / "candidates.json")
    assert len(rows) == 1089 and set(rows) == {
        u for u in candidates if labels[u] is not None
    }
    assert len(candidates) == 1096 and sum(map(len, jobs.values())) == 1097
    assignments = {}
    for uid, c in candidates.items():
        k = c["key"]
        job = jobs[("journal_" if linked else "index_") + k][uid]
        names = c.get("aliases", {a: a for a in arms})
        assert set(names) == set(arms) and set(names.values()) == set(job["views"])
        hits = {}
        for a, name in names.items():
            seq = job["views"][name]
            assert len(seq) == 16 and sorted(set(seq)) == seq
            if uid in rows:
                lo, hi = labels[uid]
                hits[a] = int(any(lo <= t < hi for t in seq))
                assert (
                    rows[uid]["key"] == k and hits[a] == rows[uid][fields.get(a, a)]
                ), (uid, a)
        assignments[uid] = (k, names, job["views"], hits)
    if assignments_only:
        return {a: sum(h[a] for *_, h in assignments.values() if h) for a in arms}
    f = d / "shards/s0"
    if read(d / "control/queue_status.json")["state"] != "complete":
        raise RuntimeError("no interim analysis")
    assert (
        read(f / "progress.json")["completed"] == 1097
        and read(f / "gate.json")["delta"] <= 0.05
    )
    report = read(root / "report.json")
    assert (
        report["complete"]
        and report["design"]
        == hashlib.sha256((root / "design.json").read_bytes()).hexdigest()
    )
    eq = ROOT / read(ROOT / cfg["source"] / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    scores = {a: [] for a in arms}
    keys = []
    for uid, (k, names, views, hits) in assignments.items():
        raw = read(f / (uid + ".json"))
        assert {a: x["presentation"] for a, x in raw.items()} == views
        assert len({x["tokens"] for x in raw.values()}) == 1
        keys.append(k)
        for a, name in names.items():
            r = raw[name]
            x, z = r["original"], r["projected"]
            assert (
                len(x) == len(z) == 4
                and np.isfinite(x + z).all()
                and r["image_tokens"] == 1344
            )
            winners = [i for i, v in enumerate(x) if v == max(x)]
            y = gold[uid]
            assert y in range(4)
            scores[a].append(
                [
                    24 // len(winners) if y in winners else 0,
                    int(winners[0] == y),
                    int(max(winners, key=z.__getitem__) == y),
                ]
            )
    scores = {a: np.array(x) for a, x in scores.items()}
    totals = {a: v.sum(0) / [24, 1, 1] for a, v in scores.items()}
    assert all(t[0] == report["totals"][a] for a, t in totals.items())
    effects = {}
    main = arms[0]
    for a in arms[1:]:
        delta = scores[main] - scores[a]
        for i, (metric, scale) in enumerate(
            zip(["mean_rule", "bf16", "projection"], [24, 1, 1])
        ):
            test = report["tests"][a][metric]
            verify(keys, delta[:, i], scale, test)
        groups = defaultdict(list)
        for i, (*_, hits) in enumerate(assignments.values()):
            groups[str(hits[main]) + str(hits[a]) if hits else "unknown"].append(i)
        effects[a] = {
            k: dict(
                n=len(ix),
                net=delta[ix, 0].sum().item() / 24,
                win=int((delta[ix, 1] > 0).sum()),
                loss=int((delta[ix, 1] < 0).sum()),
            )
            for k, ix in groups.items()
        }
    return dict(
        totals={a: v.tolist() for a, v in totals.items()},
        by_hit_main_then_control=effects,
        verified=True,
    )


def verify(keys, values, scale, test):
    by_video = defaultdict(list)
    for k, v in zip(keys, values):
        by_video[k].append(int(v))
    sums = [sum(by_video[k]) for k in sorted(by_video)]
    counts = [len(by_video[k]) for k in sorted(by_video)]
    dist = [1]
    for v in map(abs, sums):
        dist = [a + b for a, b in zip(dist + [0] * v, [0] * v + dist)]
    observed = abs(sum(sums))
    p = sum(
        n for i, n in enumerate(dist) if abs(2 * i - len(dist) + 1) >= observed
    ) / sum(dist)
    assert abs(test["p"] - p) < 1e-12 and test["net"] == sum(sums) / scale
    draws = np.random.default_rng(1213).choice(len(sums), (10000, len(sums)))
    boot = np.array(sums)[draws].sum(1) * 100 / np.array(counts)[draws].sum(1) / scale
    np.testing.assert_allclose(np.percentile(boot, [2.5, 97.5]), test["ci"], atol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--assignments-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.assignments_only), indent=2))
