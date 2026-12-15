"""Decompose natural and reversed order effects along E -> M -> A."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_capacity_order import interval, metrics, normalized
from script.run_twin_last import ALL, ARMS, DESIGN, data, read, reader, write


def effects(x):
    res = {}
    for group in "EMA":
        res[group] = x[group + "N"] - x[group + "B"]
    for lhs, rhs, key in [
        ("E", "M", "last"),
        ("M", "A", "middle"),
        ("E", "A", "total"),
    ]:
        for a in "NB":
            res[key + a] = x[lhs + a] - x[rhs + a]
        res[key] = res[lhs] - res[rhs]
        assert np.allclose(res[key], res[key + "N"] - res[key + "B"])
    assert np.allclose(res["total"], res["last"] + res["middle"])
    return res


def summarize(rows):
    stems = [r["stem"] for r in rows]
    totals = {
        a: {k: sum(r[a][k] for r in rows) for k in ("first", "common_rule", "tie")}
        for a in ALL
    }
    tests = {}
    for field in ["common_rule", "first", "signed"]:
        x = {a: np.array([r[a][field] for r in rows], float) for a in ALL}
        for k, v in effects(x).items():
            tests.setdefault(k, {})[field] = interval(stems, v)
    sums = {a: np.stack([r["rules"][a] for r in rows]).sum(axis=0) for a in ALL}
    for k, v in effects(sums).items():
        assert abs(v.mean() / len(rows) - tests[k]["common_rule"]["mean"]) < 1e-10
        tests[k]["range"] = [int(v.min()), int(v.max())]
    trigger = False
    for k in ["last", "middle"]:
        lo, hi = tests[k]["common_rule"]["ci975"]
        trigger = trigger or lo > 0 or hi < 0
    return {
        "pairs": len(rows),
        "stems": len(set(stems)),
        "totals": totals,
        "tests": tests,
        "trigger": trigger,
    }


def validate(root, mode):
    src, sha, cases, groups, meta = data(root, mode)
    d = root / mode
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    assert read(d / "protocol.json")["parent"] == sha
    assert read(d / "cases.json") == cases and read(d / "groups.json") == groups
    for uid in cases:
        assert (d / "frames" / (uid + ".npy")).resolve() == (
            src / "readouts" / (uid + ".npy")
        ).resolve()
    prior = read(src / (mode + "_report.json"))
    print("validated", mode, len(cases), flush=True)
    return cases, groups, meta, prior


def report(root, mode, checked):
    cases, groups, meta, prior = checked
    prev = {r["uid"]: r for r in prior["rows"]}
    f = root / mode / "shards/s0"
    assert read(f / "progress.json")["completed"] == 700
    rows = []
    for g, pairs in groups.items():
        for pair in pairs:
            q = meta[pair]
            y, z = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
            r = {"uid": pair, "group": g, "stem": normalized(q), "rules": {}}
            arms = []
            for b in "AB":
                uid = pair + "_" + b
                v = read(f / (uid + ".json"))
                c = cases[uid]
                assert (
                    list(v) == ALL and len({item["tokens"] for item in v.values()}) == 1
                )
                for a, t in v.items():
                    assert t["image_tokens"] == 672 and len(t["raw"]) == len(
                        q["options"]
                    )
                    if a in c["archived"]:
                        assert t["raw"] == c["archived"][a]["raw"]
                same = c["arms"]["AN"] == c["arms"]["MN"]
                assert same == r.setdefault("same", same)
                if same:
                    assert all(v["A" + k]["raw"] == v["M" + k]["raw"] for k in "NB")
                arms.append(v)
            for a in ALL:
                r[a], r["rules"][a] = metrics(*(v[a]["raw"] for v in arms), y, z)
                if a in ARMS:
                    assert r[a] == prev[pair][a]
            rows.append(r)
    stats = summarize(rows)
    assert stats["pairs"] == 350 and stats["stems"] == 329
    assert stats["tests"]["total"] == prior["all"]["tests"]["interaction"]
    for r in rows:
        del r["rules"]
    write(
        root / (mode + "_report.json"),
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "all": stats,
            "same": sum(r["same"] for r in rows),
            "rows": rows,
        },
    )
    if mode == "7b":
        p = root / "decision.tmp"
        p.write_text("eligible" if stats["trigger"] else "not_eligible")
        p.replace(root / "decision")
    print(mode, stats["trigger"], stats["totals"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"], required=True)
    a = p.parse_args()
    root = a.out.resolve()
    checked = validate(root, a.mode)
    status = root / a.mode / "control/queue_status.json"
    while True:
        state = read(status)["state"] if status.exists() else "pending"
        if state == "complete":
            report(root, a.mode, checked)
            break
        if state == "failed":
            raise RuntimeError(a.mode)
        time.sleep(15)
