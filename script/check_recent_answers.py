"""Independent tie sensitivity and residency-to-readout cross-tabs for the FIFO study."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_switches import tabulate
from script.read_recent_video import PHASES, read, reader, write
from script.run_equal_ties import tied
from script.run_prefix_delay import inputs


def score_index(root):
    rows = {}
    for part in sorted(root.glob("part-*")):
        reader.clean.verify(part)
        assert read(part / "control/queue_status.json")["state"] == "complete"
        scores = part / "shards/s0"
        assert read(scores / "gate.json")["delta"] <= 0.05
        for k, queries in read(part / "cases.json").items():
            for uid, q in queries.items():
                assert uid not in rows
                rows[uid] = (k, q["prompt"], read(scores / (uid + ".json")))
    return rows


def verify(root):
    obj = read(root / "report.json")
    assert obj["complete"]
    prev = Path(read(root / "part-0/protocol.json")["prior"])
    old = score_index(prev)
    new = score_index(root)
    pre = read(root / "verified.json")["records"]
    p = read(Path(read(root / "gpu-8/protocol.json")["src"]) / "protocol.json")
    _, gold, _ = inputs(Path(p["base"]), Path(p["source"]))
    rows = obj["rows"]
    assert len(rows) == len(new) == len(pre) == 111
    ties = {}
    calls = 0
    for r in rows:
        u = r["uid"]
        assert (
            u not in ties
            and new[u][:2] == old[u][:2]
            and new[u][0] == gold[u]["video"] == r["key"]
        )
        score = {**new[u][2], **{a + "_W0": old[u][2][a + "_solo"] for a in PHASES}}
        assert set(score) == set(r["ok"])
        ties[u] = {}
        calls += len({tuple(rec["times"]) for rec in new[u][2].values()})
        for tag, v in score.items():
            t = v["times"]
            assert t == pre[u]["times"][tag] == r["times"][tag] and len(t) == 16
            assert v["image_tokens"] == 1344 and all(t[j] < t[j + 1] for j in range(15))
            lo, hi = gold[u]["bounds"]
            assert bool(r["hits"][tag]) == any(lo <= s < hi for s in t)
            assert r["hits"][tag] <= r["stored"][tag]
            ties[u][tag] = tied(v["raw"])
            assert r["ok"][tag] == int("ABCD"[np.argmax(v["raw"])] == gold[u]["answer"])
    assert calls == obj["calls"]
    priority = {}
    for order in itertools.permutations(range(4)):
        priority["".join("ABCD"[i] for i in order)] = {
            a: sum(
                "ABCD"[next(i for i in order if i in t[a])] == gold[u]["answer"]
                for u, t in ties.items()
            )
            for a in rows[0]["ok"]
        }
    assert priority["ABCD"] == obj["totals"]["ok"]
    comparisons = {}
    for name, metrics in obj["metrics"].items():
        a, b = metrics["ok"]["terms"]
        diffs = [v[a] - v[b] for v in priority.values()]
        assert (
            diffs[0] == metrics["ok"]["net"]
            and abs(np.mean(diffs) - len(rows) * metrics["credit"]["mean"]) < 1e-7
        )
        shared = [len(set(r["times"][a]) & set(r["times"][b])) for r in rows]
        additions = [r for r in rows if r["stored"][a] and not r["stored"][b]]
        cross = tabulate(rows, b, a)
        assert sum(g["net"] for g in cross.values()) == diffs[0]
        comparisons[name] = {
            "priority_range": [min(diffs), max(diffs)],
            "mean_shared": float(np.mean(shared)),
            "unchanged": shared.count(16),
            "hit_groups": cross,
            "newly_stored": {
                "n": len(additions),
                "read": sum(r["hits"][a] for r in additions),
                "net": sum(r["ok"][a] - r["ok"][b] for r in additions),
            },
        }
    write(
        root / "answers_check.json",
        {
            "at": reader.now(),
            "calls": calls,
            "priority": priority,
            "comparisons": comparisons,
        },
    )
    for k, v in comparisons.items():
        print(k, v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    verify(p.parse_args().out.resolve())
