"""Validate mixed reads independently of the selector and analysis constructors."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.read_jitter import HEADER, PHASES, RecentKey8, load, read, reader, write


def reconstruct(t, s):
    order = np.argsort(-np.asarray(s), kind="stable")
    take = list(order[:8])
    for i in range(8):
        a = 160 + 4 * i
        candidates = set(range(a, a + 4)).difference(take)
        if candidates:
            take.append(min(candidates, key=lambda j: (abs(j - a - 1.5), j)))
    extra = [j for j in order if j >= 160 and j not in take]
    selection = sorted(t[j] for j in take + extra[: 16 - len(take)])
    assert len(selection) == len(set(selection)) == 16
    return selection


def check(root, prepare=False):
    plan = read(root / "design.json")
    base = ROOT / plan["source"]
    groups, prompts, gold, _ = load(base)
    gate = ROOT / plan["gate"]
    assert read(gate / "checked.json")["complete"]
    choices = {(x["uid"], x["phase"]): x["choice"] for x in read(gate / "choices.json")}
    loc = {k: base / p for p, c in groups.items() for k in c}
    if not prepare:
        data = read(root / "report.json")
        assert data["complete"] and data["calls"] == 843
        results = {(r["uid"], r["phase"]): r for r in data["rows"]}
    seen = set()
    tally = Counter()
    totals = Counter()
    for folder in sorted(root.glob("part-*")):
        reader.clean.verify(folder)
        for k, cases in read(folder / "cases.json").items():
            d = loc[k] / "gpu-32/shards/s0"
            original = read(d / (k + ".json"))["rows"]
            for u, q in cases.items():
                assert q["prompt"] == prompts[k][u]["prompt"] and gold[u]["video"] == k
                lo, hi = gold[u]["bounds"]
                if not prepare:
                    record = read(folder / "shards/s0" / f"{u}.json")
                    y = "ABCD".index(gold[u]["answer"])
                    old = read(loc[k] / "qa/shards/s0" / f"{u}.json")
                for p, _ in PHASES:
                    v = original[u][p]
                    n = v["n"]
                    state = RecentKey8.restore((d / k / f"{n}.bin").read_bytes(), 32)
                    times = [
                        HEADER.unpack_from(v)[0] / 1000 for v in state.entries.values()
                    ]
                    ts = reconstruct(times, v["scores"])
                    assert q["selections"][p] == ts and ts[-1] < n
                    assert (u, p) not in seen
                    seen.add((u, p))
                    switch = choices[u, p] == "uniform"
                    switched = ts if switch else v["times"]
                    for name, seq in [
                        ("global", v["times"]),
                        ("mix", ts),
                        ("adaptive", switched),
                    ]:
                        tally[p + "_" + name] += int(any(lo <= t < hi for t in seq))
                    if prepare:
                        continue
                    r = results[u, p]
                    z = record[p]
                    assert (
                        z["times"] == ts
                        and r["switch"] == switch
                        and z["image_tokens"] == 1344
                    )
                    global_ = old[p + "_W32"]
                    mixed = int(np.argmax(z["raw"]) == y)
                    g = int(np.argmax(global_["raw"]) == y)
                    chosen = mixed if switch else g
                    assert (
                        chosen == r["ok"]["adaptive"]
                        and g == r["ok"]["W32"]
                        and mixed == r["ok"]["mix"]
                    )
                    assert (
                        int(any(lo <= t < hi for t in switched))
                        == r["hits"]["adaptive"]
                    )
                    totals[k] += chosen - g
    assert len(seen) == 843 and seen == set(choices)
    output = {"n": len(seen), "hits": tally}
    if not prepare:
        z = data["all"]["tests"]["adaptive_W32"]["ok"]
        diffs = list(totals.values())
        assert (
            len(diffs) == 42
            and sum(diffs) == z["net"]
            and exact(diffs) == z["video_sign_flip_p"]
        )
        output.update(
            complete=True,
            net=sum(diffs),
            p=exact(diffs),
            net_drop_one=[sum(diffs) - max(diffs), sum(diffs) - min(diffs)],
        )
        assert output["hits"] == read(root / "geometry.json")["hits"]
    write(root / ("geometry.json" if prepare else "checked.json"), output)
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    check(a.out.resolve(), a.prepare)
