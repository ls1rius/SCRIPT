"""Verify visual inputs, independent calls and tie sensitivity across the same questions."""

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_prefix_delay import ARMS, build, evidence, read, reader, write
from script.run_equal_ties import tied
from script_core.delay_protocol import profile
from script_core.order_cross import video_interval


def run(root):
    obj = read(root / "report.json")
    assert obj["complete"] and read(root / "packets.json")["complete"]
    index = {r["uid"]: r for r in obj["rows"]}
    parts, tasks, _, gold, _ = build(root / "gpu")
    calls = 0
    for j, ks in enumerate(parts):
        part = root / f"part-{j}"
        reader.clean.verify(part)
        assert read(part / "control/queue_status.json")["state"] == "complete"
        for k in ks:
            for u, q in tasks[k].items():
                r = index[u]
                assert r["key"] == k and r["selected"] == q["selections"]
                result = read(part / "shards/s0" / (u + ".json"))
                r["answer"] = gold[u]["answer"]
                r["ties"] = {}
                seen = {}
                for a in ARMS:
                    z = result[a]
                    key = tuple(r["selected"][a])
                    assert list(key) == z["times"] and z == seen.setdefault(key, z)
                    assert evidence(z["raw"], r["answer"]) == r["scores"][a]
                    r["ties"][a] = tied(z["raw"])
                calls += len(seen)
    assert calls == obj["calls"] and len(index) == profile(root).eligible
    priorities = {}
    for p in itertools.permutations(range(4)):
        priorities["".join("ABCD"[i] for i in p)] = {
            a: sum(
                "ABCD"[next(i for i in p if i in r["ties"][a])] == r["answer"]
                for r in index.values()
            )
            for a in ARMS
        }
    assert priorities["ABCD"] == obj["correct"]
    checks = {}
    for label, c in obj["pairs"].items():
        a, b = c["terms"]
        ds = [x[a] - x[b] for x in priorities.values()]
        delta = [r["ok"][a] - r["ok"][b] for r in index.values()]
        stats = video_interval([r["key"] for r in index.values()], delta)
        assert sum(delta) == c["net"] and abs(stats["mean"] * 100 - c["pp"]) < 1e-9
        assert abs(sum(ds) / 24 / len(index) - c["credit"]["mean"]) < 1e-9
        checks[label] = {
            "min_net": min(ds),
            "max_net": max(ds),
            "videos_positive": sum(v > 0 for v in stats["per_video_sum"].values()),
            "videos_negative": sum(v < 0 for v in stats["per_video_sum"].values()),
        }
    write(
        root / "answers_check.json",
        {"at": reader.now(), "calls": calls, "checks": checks, "rules": priorities},
    )
    print(calls, checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
