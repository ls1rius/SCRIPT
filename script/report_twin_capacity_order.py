"""Measure capacity by order interaction within TwinPast questions."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_ties import metrics, normalized
from script.run_order_extension import verify
from script.run_twin_capacity_order import (
    ARMS,
    DESIGN,
    GROUPS,
    arms,
    positions,
    read,
    reader,
    write,
)


def effects(e, b, a, r):
    return {
        "exact": e - b,
        "approx": a - r,
        "interaction": (e - b) - (a - r),
        "natural_change": a - e,
        "reverse_change": r - b,
    }


def interval(stems, x):
    ids, c = np.unique(stems, return_inverse=True)
    counts = np.bincount(c)
    sums = np.bincount(c, weights=x)
    draws = np.random.default_rng(1213).integers(len(ids), size=(10000, len(ids)))
    samples = sums[draws].sum(1) / counts[draws].sum(1)
    return {
        "mean": float(np.mean(x)),
        "ci975": np.quantile(samples, [0.0125, 0.9875]).tolist(),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def summarize(rows):
    keys = [r["stem"] for r in rows]
    totals = {
        a: {f: sum(r[a][f] for r in rows) for f in ("first", "common_rule", "tie")}
        for a in ARMS
    }
    tests = {}
    for field in ("first", "common_rule", "signed"):
        for name, value in effects(
            *(np.array([r[a][field] for r in rows], float) for a in ARMS)
        ).items():
            tests.setdefault(name, {})[field] = interval(keys, value)
    for name, value in effects(
        *(np.stack([r["rules"][a] for r in rows]).sum(axis=0) for a in ARMS)
    ).items():
        assert (
            abs(value.mean() / len(rows) - tests[name]["common_rule"]["mean"]) < 1e-10
        )
        tests[name]["range"] = [int(value.min()), int(value.max())]
    lo, hi = tests["interaction"]["common_rule"]["ci975"]
    trigger = tests["approx"]["common_rule"]["ci975"][0] > 0 or lo > 0 or hi < 0
    return {
        "pairs": len(rows),
        "stems": len(set(keys)),
        "tests": tests,
        "trigger": trigger,
        "totals": totals,
    }


def check(root, mode):
    assert reader.sha(root / "design.json") == DESIGN
    d = root / mode
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "report.json") == spec["source_sha"]
    _, _, meta = verify(ROOT / read(src / "design.json")["study"])
    groups = read(d / "groups.json")
    cases = read(d / "cases.json")
    assert len(cases) == 700
    for g, pairs in groups.items():
        assert pairs == read(src / g / "pilot.json")
        orig = read(src / g / "cases.json")
        path = Path(read(src / g / "protocol.json")["source"])
        prior = read(path / "cases.json")
        for pair in pairs:
            for branch in "AB":
                u = pair + "_" + branch
                c = cases[u]
                assert all(
                    c[k] == meta[pair][k] == orig[u][k] for k in ["question", "options"]
                )
                assert c["times"][-1] < meta[pair]["t_query"]
                refs = prior[u]
                indices = refs.get("ordinals", list(range(len(refs["times"]))))
                assert c["n"] == refs.get("observations", len(indices))
                union, views = arms(positions(c["n"]))
                assert (
                    c["arms"] == views
                    and c["ordinals"] == union
                    and c["untimed"] == ARMS
                )
                loc = [indices.index(j) for j in union]
                assert [refs["times"][j] for j in loc] == c["times"]
                for arm in "NB":
                    assert [loc[j] for j in views["E" + arm]] == orig[u]["arms"][arm]
                old = np.load(
                    src / g / "frames" / (u + ".npy"), mmap_mode="r", allow_pickle=False
                )
                fresh = np.load(d / "frames" / (u + ".npy"), allow_pickle=False)
                assert np.array_equal(old[loc], fresh)
                if mode == "7b":
                    archive = read(src / g / "shards/s0" / (u + ".json"))
                    assert all(
                        c["archived"]["E" + k]["raw"] == archive[k]["raw"] for k in "NB"
                    )
                else:
                    assert "archived" not in c
    print("checked", mode, len(cases), flush=True)
    return cases, groups, meta


def report(root, mode):
    cases, groups, meta = check(root, mode)
    d = root / mode
    f = d / "shards/s0"
    assert (
        read(d / "control/queue_status.json")["state"] == "complete"
        and read(f / "progress.json")["completed"] == 700
    )
    result = []
    for g in GROUPS:
        for pair in groups[g]:
            q = meta[pair]
            y, z = ["ABCDEF".index(q["answer_" + a]) for a in "ab"]
            row = {"uid": pair, "stem": normalized(q), "group": g, "rules": {}}
            branches = []
            for b in "AB":
                uid = pair + "_" + b
                c = cases[uid]
                v = read(f / (uid + ".json"))
                assert (
                    list(v) == ARMS
                    and len({item["tokens"] for item in v.values()}) == 1
                )
                assert all(
                    item["image_tokens"] == 672
                    and len(item["raw"]) == len(q["options"])
                    for item in v.values()
                )
                for arm in "NB":
                    if mode == "7b":
                        assert v["E" + arm]["raw"] == c["archived"]["E" + arm]["raw"]
                    if c["arms"]["E" + arm] == c["arms"]["A" + arm]:
                        assert v["E" + arm]["raw"] == v["A" + arm]["raw"]
                row["shared" + b] = len(set(c["arms"]["EN"]) & set(c["arms"]["AN"]))
                branches.append(v)
            for a in ARMS:
                row[a], row["rules"][a] = metrics(
                    *(v[a]["raw"] for v in branches), y, z
                )
            result.append(row)
    stats = summarize(result)
    assert stats["pairs"] == 350 and stats["stems"] == 329
    subsets = {g: summarize([r for r in result if r["group"] == g]) for g in GROUPS}
    for r in result:
        del r["rules"]
    write(
        root / f"{mode}_report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "all": stats,
            "groups": subsets,
            "rows": result,
        },
    )
    if mode == "7b":
        (root / "decision.tmp").write_text(
            "eligible" if stats["trigger"] else "not_eligible"
        )
        (root / "decision.tmp").replace(root / "decision")
    print(mode, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"], required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    if a.check:
        check(root, a.mode)
    else:
        path = root / a.mode / "control/queue_status.json"
        while not path.exists() or read(path)["state"] != "complete":
            if path.exists() and read(path)["state"] == "failed":
                raise RuntimeError(a.mode)
            time.sleep(15)
        report(root, a.mode)
