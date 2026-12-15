"""Fit a prefix stopping policy and evaluate matched transition paths."""

import argparse
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_diverse_read import (
    banks,
    contrast,
    kernels,
    lv_banks,
    lv_labels,
    read,
    reader,
    regularize,
    select,
    write,
)
from script_core.exchange_risk import decide, fit, path
from script_core.order_cross import video_interval

DESIGN = "f78f6118332d81a04d724b6a527e6b8aa1b09f2eb40e2380747896b5b6acfc59"


def paths(stream, saved=None):
    for k, us, keys, t, s in stream:
        v, T = kernels(keys, t)
        hybrid = select(s, regularize((v + T) / 2), [4.0])[:, 0]
        for u, row, indices in zip(us, s, hybrid, strict=True):
            steps, X = path(row, indices.tolist())
            if saved is not None:
                q = saved[u]
                assert q["clip"] == k and q["times"] == t.tolist()
                assert steps[0].tolist() == sorted(q["ranks"]["raw"][:16])
                assert indices.tolist() == q["ranks"]["hybrid"][:16]
            yield u, k, t, steps, X


def train(base, labels):
    fixed = np.zeros(9, dtype=int)
    cases = []
    seen = set()
    for u, k, t, steps, X in paths(banks(base, True)):
        g = labels[u]
        assert g["clip"] == k and u not in seen
        seen.add(u)
        hits = ((g["lo"] <= t[steps]) & (t[steps] < g["hi"])).any(axis=1).astype(int)
        fixed += hits[np.arange(9) * len(X) // 8]
        cases.append((X, hits))
    assert seen == set(labels) and len(seen) == 1067
    return {**fit(cases), "fraction": int(fixed.argmax()), "counts": fixed.tolist()}


def assignments(stream, saved, model):
    result = {}
    for u, k, t, steps, X in paths(stream, saved):
        assert u not in result
        j, delta = decide(model, X)
        n = len(X)
        result[u] = {
            "clip": k,
            "steps": steps.tolist(),
            "delta": delta,
            "index": {
                "raw": 0,
                "half": n // 2,
                "hybrid": n,
                "fixed": model["fraction"] * n // 8,
                "learned": j,
            },
        }
    assert result.keys() == saved.keys()
    return result


def evaluate(picks, saved, labels, old):
    prev = {r["uid"]: r["ok"] for r in old["rows"]}
    rows = []
    ranks = defaultdict(list)
    for u, d in picks.items():
        if u not in labels:
            continue
        q = saved[u]
        g = labels[u]
        assert d["clip"] == g["clip"]
        marked = {j for j, t in enumerate(q["times"]) if g["lo"] <= t < g["hi"]}
        hits = [int(bool(marked.intersection(a))) for a in d["steps"]]
        ok = {m: hits[p] for m, p in d["index"].items()}
        ok["oracle"] = max(hits)
        assert all(ok[a] == prev[u][a] for a in ("raw", "hybrid"))
        group = ["zero", "one", "multi"][min(2, len(marked))]
        for j, (x, y) in enumerate(itertools.pairwise(hits)):
            if x > y:
                a = set(d["steps"][j]) - set(d["steps"][j + 1])
                assert len(a) == 1 and a <= marked
                ranks[group].append(q["ranks"]["raw"].index(next(iter(a))) + 1)
        changes = np.diff(hits)
        rows.append(
            {
                "uid": u,
                "key": g["video"],
                "ok": ok,
                "index": d["index"],
                "group": group,
                "hits": hits,
                "gain": int(sum(changes == 1)),
                "loss": int(sum(changes == -1)),
            }
        )
    assert len(rows) == len(prev)
    groups = {}
    for group in ("zero", "one", "multi", "all"):
        r = [z for z in rows if group == "all" or z["group"] == group]
        counts = {a: sum(z["ok"][a] for z in r) for a in r[0]["ok"]}
        gain = sum(z["gain"] for z in r)
        loss = sum(z["loss"] for z in r)
        assert gain - loss == counts["hybrid"] - counts["raw"]
        groups[group] = {
            "n": len(r),
            "counts": counts,
            "gain": gain,
            "loss": loss,
            "repeated": sum(z["gain"] + z["loss"] >= 2 for z in r),
        }
    # Exact mean over assignments of learned prefix lengths within same-length paths.
    freq = defaultdict(Counter)
    for r in rows:
        freq[len(r["hits"])][r["index"]["learned"]] += 1
    diffs = []
    for r in rows:
        c = freq[len(r["hits"])]
        expected = sum(r["hits"][j] * n for j, n in c.items()) / sum(c.values())
        r["permuted"] = expected
        diffs.append(100 * (r["ok"]["learned"] - expected))
    perm = video_interval([r["key"] for r in rows], diffs)
    del perm["per_video_sum"]
    tests = {
        k: contrast(rows, {"learned": 1, k: -1})
        for k in ("raw", "hybrid", "half", "fixed")
    }
    passed = {
        k: t["ci_pp"][0] > 0 and t["video_sign_flip_p"] < 0.05 for k, t in tests.items()
    }
    return {
        "groups": groups,
        "tests": tests,
        "passed": passed,
        "permuted": perm,
        "lost_at": {k: dict(Counter(a)) for k, a in ranks.items()},
        "stops": dict(Counter(r["index"]["learned"] for r in rows)),
        "rows": rows,
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    ref = ROOT / plan["base"]
    assert reader.sha(ref / "report.json") == plan["sha"]
    spec = read(ref / "design.json")
    tr, val, lv = [ROOT / spec[a] for a in ("train", "val", "lv")]
    split = read(ROOT / read(val / "design.json")["input"] / "matches.json")
    assert not {r["video"] for r in split["train"]} & {r["video"] for r in split["val"]}
    model = train(tr, {g["id"]: g for g in split["train"]})
    write(root / "model.json", model)
    print(model["counts"], model["fraction"], flush=True)
    for tag, stream in [("nlq", banks(val, False)), ("lv", lv_banks(lv))]:
        old = read(ref / f"{tag}_readouts.json")
        chosen = assignments(stream, old, model)
        write(root / f"{tag}_selection.json", chosen)
    results = {}
    for tag in ["nlq", "lv"]:
        labels = {g["id"]: g for g in split["val"]} if tag == "nlq" else lv_labels(lv)
        results[tag] = evaluate(
            read(root / f"{tag}_selection.json"),
            read(ref / f"{tag}_readouts.json"),
            labels,
            read(ref / "report.json")[tag],
        )
        print(tag, results[tag]["groups"], flush=True)
    qa = all(z["passed"]["raw"] for z in results.values())
    advantage = all(
        z["passed"][k] for z in results.values() for k in ("fixed", "hybrid")
    )
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "run_qa": qa,
            "advantage": advantage,
            **results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
