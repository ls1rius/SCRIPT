"""Recompute all 2x2 retrieval tables and counterfactual temporal coverage."""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.encode_query_center import source
from script.fit_slot_rank import banks, lv_banks, lv_labels
from script.report_mid_ties import inference
from script.run_reciprocal import DESIGN, read, reader, write
from script_core.reciprocal_read import coverage, disjoint

METHODS = ("raw", "center", "hybrid")


def strict(own_a, own_b, cross_a, cross_b):
    if own_a and own_b and not (cross_a or cross_b):
        return 1
    if cross_a and cross_b and not (own_a or own_b):
        return -1
    return 0


def boot(keys, values):
    _, ix = np.unique(keys, return_inverse=True)
    n = np.bincount(ix)
    z = np.bincount(ix, weights=values)
    draws = np.random.default_rng(1213).integers(len(n), size=(10000, len(n)))
    v = 100 * z[draws].sum(1) / n[draws].sum(1)
    return {
        "pp": float(100 * np.mean(values)),
        "ci": np.quantile(v, [0.025, 0.975]).tolist(),
    }


def assess(stream, lists, labels, old):
    pairs = []
    checks = []
    count = 0
    for k, us, _, t, _ in stream:
        assert all(lists[u]["clip"] == k for u in us)
        if len(us) < 2:
            continue
        selected = {
            m: np.array([lists[u]["ranks"][m][:16] for u in us]) for m in METHODS
        }
        members = [i for i, u in enumerate(us) if u in labels]
        spans = {i: (labels[us[i]]["lo"], labels[us[i]]["hi"]) for i in members}
        hits = {}
        for i in members:
            u = us[i]
            lo, hi = spans[i]
            pos = (t >= lo) & (t < hi)
            r = {"uid": u, "key": labels[u]["video"]}
            for m, idx in selected.items():
                z = pos[idx].any(axis=1)
                hits[i, m] = z
                own = int(z[i])
                donor = float(np.delete(z, i).mean())
                assert (
                    own == old[u]["ok"][m]
                    and abs(donor - old[u]["metrics"][m]["donor"]) < 1e-12
                )
                geo = np.array(
                    [
                        coverage(sorted(seq.tolist()), len(t), int(pos.sum()))
                        for seq in idx
                    ]
                )
                r[m] = {
                    "own": own,
                    "donor": donor,
                    "match": own - donor,
                    "geometry": float(geo[i]),
                    "other_geometry": float(np.delete(geo, i).mean()),
                    "above_geometry": own - float(geo[i]),
                }
            checks.append(r)
        for i, j in combinations(members, 2):
            if not disjoint(spans[i], spans[j]):
                continue
            u, v = us[i], us[j]
            assert labels[u]["video"] == labels[v]["video"]
            row = {"key": labels[u]["video"], "uids": [u, v]}
            for m in METHODS:
                a, b = hits[i, m], hits[j, m]
                row[m] = strict(a[i], b[j], a[j], b[i])
                if m == "raw" and row[m] == 1:
                    count += int(
                        sum(spans[i][0] <= x < spans[i][1] for x in t[selected[m][i]])
                        == sum(
                            spans[j][0] <= x < spans[j][1] for x in t[selected[m][j]]
                        )
                    )
            pairs.append(row)
    keys = np.array([p["key"] for p in pairs])
    qkeys = np.array([q["key"] for q in checks])
    stats = {}
    raw = np.array([p["raw"] for p in pairs])
    for m in METHODS:
        cur = np.array([p[m] for p in pairs])
        query = {}
        for tag in checks[0][m]:
            v = np.array([q[m][tag] for q in checks])
            delta = v - np.array([q["raw"][tag] for q in checks])
            query[tag] = {"mean": float(v.mean()), "change": boot(qkeys, delta)}
        stats[m] = {
            "positive": int(sum(cur == 1)),
            "inverse": int(sum(cur == -1)),
            "net": int(cur.sum()),
            "delta": inference(keys, cur - raw),
            "query": query,
        }
    return {
        "pairs": len(pairs),
        "videos": len(set(keys)),
        "equal_hits": count,
        "questions": len(checks),
        "sources": len(set(qkeys)),
        "stats": stats,
        "rows": pairs,
        "targets": checks,
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    cent = ROOT / cfg["center"]
    ref = read(cent / "report.json")
    c, _, splits = source(cent)
    lv = ROOT / c["lv"]
    results = {}
    for name, stream, labels in [
        ("nlq", banks(ROOT / c["val"], False), {g["id"]: g for g in splits["val"]}),
        ("lv", lv_banks(lv), lv_labels(lv)),
    ]:
        f = cent / (name + "_readouts.json")
        assert reader.sha(f) == cfg["readouts"][name]
        old = {z["uid"]: z for z in ref[name]["rows"]}
        results[name] = r = assess(stream, read(f), labels, old)
        print(name, r["questions"], r["pairs"], r["equal_hits"], flush=True)
        if name == "lv":
            eligible = {frozenset(p["uids"]) for p in r["rows"] if p["raw"] == 1}
            assert all(
                frozenset(p["uids"]) in eligible for p in read(root / "7b/pairs.json")
            )
    write(root / "retrieval.json", {"design": DESIGN, "at": reader.now(), **results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
