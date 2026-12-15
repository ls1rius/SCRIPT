"""Independent rank/geometry checks for every held-out offset and clustered QA sign tests."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.read_jitter import CHUNKS, DESIGN, PHASES, jitter, load, read, reader, write
from script.run_equal_ties import tied


def audit(root):
    groups, prompts, gold, _ = load(root)
    data = read(root / "report.json")
    assert reader.sha(root / "design.json") == DESIGN and data["complete"]
    lookup = {r["uid"]: r for r in data["rows"]}
    geometry = read(root / "geometry.json")["rows"]
    assert len(lookup) == 281 and set(geometry) == set(lookup)
    by_video = {}
    calls = 0
    allids = set()
    for part in CHUNKS:
        qa = root / part / "qa"
        reader.clean.verify(qa)
        assert read(qa / "control/queue_status.json")["state"] == "complete"
        queued = read(qa / "cases.json")
        assert set(queued) == {k for k, c in groups[part].items() if c["asks"]}
        for k, tasks in queued.items():
            assert set(tasks) == set(groups[part][k]["asks"])
            for u, task in tasks.items():
                assert task["prompt"] == prompts[k][u]["prompt"] and u not in allids
                allids.add(u)
                r = lookup[u]
                assert (
                    r["key"] == gold[u]["video"] == k
                    and r["answer"] == gold[u]["answer"]
                )
                lo, hi = gold[u]["bounds"]
                offset = geometry[u]["offset"]
                assert jitter(u) == offset == r["offset"]
                truth = "ABCD".index(r["answer"])
                observed = read(qa / "shards/s0" / (u + ".json"))
                assert set(observed) == set(r["ok"]) == set(task["selections"])
                calls += len({tuple(z["times"]) for z in observed.values()})
                for a, z in observed.items():
                    phase, name = a.split("_")
                    n = hi + offset + dict(PHASES)[phase]
                    x = geometry[u]
                    geom = {
                        "R0": x["ages"][offset],
                        "R32": x["middle"],
                        "R568": x["remote"],
                    }[phase]
                    assert r["stored"][a] == geom["W32" if name == "uniform" else name]
                    times = z["times"]
                    assert (
                        times
                        == sorted(set(times))
                        == task["selections"][a]
                        == r["times"][a]
                    )
                    assert (
                        len(times) == 16 and times[-1] < n and z["image_tokens"] == 1344
                    )
                    assert (
                        int(any(lo <= t < hi for t in times))
                        == r["hits"][a]
                        <= r["stored"][a]
                    )
                    if name == "uniform":
                        assert r["hits"][a] == geom[name]
                        assert [int(t) - n for t in times] == [
                            -32,
                            -30,
                            -28,
                            -26,
                            -24,
                            -22,
                            -20,
                            -18,
                            -15,
                            -13,
                            -11,
                            -9,
                            -7,
                            -5,
                            -3,
                            -1,
                        ]
                    assert tied(z["raw"]) == r["ties"][a]
                    assert int(np.argmax(z["raw"]) == truth) == r["ok"][a]
                by_video.setdefault(k, Counter())
                by_video[k].update(r["ok"])
                by_video[k].update(n=1)
    assert allids == set(lookup) and calls == data["calls"] and len(by_video) == 42
    checks = {}
    for name, a, b in [("reserve", "W32", "W8"), ("read", "uniform", "W32")]:
        net = []
        macro = []
        for v in by_video.values():
            diff = (v["R0_" + a] - v["R0_" + b]) - (v["R568_" + a] - v["R568_" + b])
            net.append(diff)
            macro.append(diff / v["n"])
        test = data["contrasts"][name]["interaction"]["ok"]
        assert sum(net) == test["net"] and exact(net) == test["video_sign_flip_p"]
        checks[name] = {
            "per_video": dict(zip(by_video, net, strict=True)),
            "drop_one_net_range": [sum(net) - max(net), sum(net) - min(net)],
            "video_equal_weight_pp": float(100 * np.mean(macro)),
        }
    write(
        root / "answers_check.json",
        {
            "complete": True,
            "at": reader.now(),
            "calls": calls,
            "verified": len(allids),
            "checks": checks,
        },
    )
    print("verified", len(allids), calls, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    audit(p.parse_args().out.resolve())
