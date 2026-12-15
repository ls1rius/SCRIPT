"""Cross endpoint exchange with interior reversal in the first eight retained frames."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_history_reader import pilot, read, reader, write

ARMS = ["first8", "middle_rev", "edge_swap", "first8_rev"]
CACHED = ["spread16", "first8", "first8_rev"]


def orders(a):
    if len(a) != 8 or sorted(set(a)) != a:
        raise ValueError("need eight different ordered frame indices")
    return dict(
        zip(ARMS, [a, a[:1] + a[-2:0:-1] + a[-1:], a[-1:] + a[1:-1] + a[:1], a[::-1]])
    )


def prepare(source, out):
    if out.exists():
        raise ValueError(out)
    plan = read(source / "protocol.json")
    assert (
        plan["method"] == "history-local-order-v1"
        and not plan["large"]
        and read(source / "report.json")["complete"]
    )
    cases = read(source / "cases.json")
    hashes = read(source / "frozen_hashes.json")
    for rel in [
        "cases.json",
        "protocol.json",
        "pilot.json",
        "meta/data.jsonl",
        "coverage.json",
    ] + [f"frames/{uid}.npy" for uid in cases]:
        assert reader.sha(source / rel) == hashes[rel]
    coverage = read(source / "coverage.json")
    for uid, c in cases.items():
        ref = c["arms"]["spread16"]
        a = ref[:8]
        arms = {"spread16": ref, **orders(a)}
        clock = {k: sorted(v) for k, v in arms.items()}
        old = read(source / "shards/s0" / f"{uid}.json")
        for k in CACHED:
            assert c["arms"][k] == arms[k] and c["clock"][k] == clock[k]
        c.update(arms=arms, clock=clock, archived={k: old[k] for k in CACHED})
        coverage["by_branch"][uid] = {
            k: coverage["by_branch"][uid][k if k == "spread16" else "first8"]
            for k in arms
        }
    coverage["pair_total"] = {
        k: coverage["pair_total"][k if k == "spread16" else "first8"] for k in arms
    }
    out.mkdir(parents=True)
    (out / "frames").symlink_to(source / "frames", target_is_directory=True)
    (out / "meta").mkdir()
    for rel in ["pilot.json", "meta/data.jsonl"]:
        shutil.copyfile(source / rel, out / rel)
    write(out / "cases.json", cases)
    write(out / "coverage.json", coverage)
    protocol = {
        "method": "history-endpoints-v1",
        "at": reader.now(),
        "model": plan["model"],
        "large": False,
        "compare_anchor": True,
        "pairs": plan["pairs"],
        "source": str(source),
        "arms": list(arms),
        "primary": [["first8", "middle_rev"]],
        "secondary": [
            ["first8", "edge_swap"],
            ["edge_swap", "first8_rev"],
            ["middle_rev", "first8_rev"],
            ["edge_swap", "middle_rev"],
        ],
        "notes": "Exploratory after both first8 reversal results. Pool all 209 non-overlapping pairs for the primary exact two-sided paired binomial test, positive if net > 0 and p < .05. Report both subsets and pair-level bootstrap separately. Keep both endpoint frames and change only interior RGB at slots 2..7. Slot clock stays fixed, original labels always used. Also swap endpoints alone or jointly. This diagnostic cannot establish understanding of a physically reversed scene.",
    }
    pilot.freeze(out, arms=list(arms), protocol=protocol)


def collect(root):
    plan = read(root / "protocol.json")
    assert (
        plan["method"] == "history-endpoints-v1"
        and read(root / "report.json")["complete"]
    )
    src = Path(plan["source"])
    cases = read(root / "cases.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    hits = {}
    for uid in read(root / "pilot.json"):
        both = np.ones(4, dtype=bool)
        for b in "AB":
            k = uid + "_" + b
            c = cases[k]
            rows = read(root / "shards/s0" / f"{k}.json")
            archived = read(src / "shards/s0" / f"{k}.json")
            for arm in CACHED:
                assert np.allclose(
                    rows[arm]["raw"], archived[arm]["raw"], atol=0.05, rtol=0
                )
                assert np.argmax(rows[arm]["raw"]) == np.argmax(archived[arm]["raw"])
            a = c["arms"]["spread16"][:8]
            for arm, v in orders(a).items():
                assert c["arms"][arm] == v and c["clock"][arm] == a
                assert (
                    rows[arm]["image_tokens"] == 672
                    and rows[arm]["tokens"] == rows["first8"]["tokens"]
                )
            both &= [
                "ABCDEF"[np.argmax(rows[arm]["raw"])]
                == labels[uid]["answer_" + b.lower()]
                for arm in ARMS
            ]
        hits[uid] = both
    return hits


def summarize(hits):
    x = np.array(list(hits.values()), dtype=float)
    a, m, e, r = x.T
    draws = np.random.default_rng(1213).integers(len(x), size=(20000, len(x)))
    result = {}
    for key, d in {
        "middle_fixed_edges": a - m,
        "edges_fixed_middle": a - e,
        "middle_mean": (a - m + e - r) / 2,
        "edges_mean": (a - e + m - r) / 2,
        "interaction": a - m - e + r,
        "middle_minus_edges": e - m,
    }.items():
        v = {
            "pp": 100 * d.mean(),
            "ci": np.quantile(100 * d[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        }
        if key in ["middle_fixed_edges", "edges_fixed_middle", "middle_minus_edges"]:
            g, l = int((d > 0).sum()), int((d < 0).sum())
            v.update(gains=g, losses=l, p=binomtest(g, g + l).pvalue if g + l else 1)
        result[key] = v
    return {
        "n": len(x),
        "counts": dict(zip(ARMS, x.astype(int).sum(axis=0).tolist())),
        "effects": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "analyze"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a.source.resolve(), a.out.resolve())
    else:
        x, y = [collect(a.out / k) for k in ["dev", "replica"]]
        assert (len(x), len(y)) == (120, 89) and not x.keys() & y.keys()
        result = {
            k: summarize(v) for k, v in [("dev", x), ("replica", y), ("all", x | y)]
        }
        write(a.out / "analysis.json", result)
        print(result)
