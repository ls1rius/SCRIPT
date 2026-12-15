"""Learn only a redundancy strength on NLQ train, transfer without readjustment."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fit_slot_rank import (
    banks,
    contrast,
    lv_banks,
    lv_labels,
    read,
    reader,
    write,
)
from script_core.diverse_read import kernels, regularize, select
from script_core.spaced_readout import permutation, suppress

DESIGN = "f3bf94184718fa5151afbcc409b369c04bf09f89c62eaeb958707fc824f3bcd4"
GRID = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
CUTS = (4, 8, 16, 32)
METHODS = ("hybrid", "temporal", "visual")


def candidates(stream, params=None):
    for k, us, keys, ts, s in stream:
        assert len(ts) == 192
        v, t = kernels(keys, ts)
        matrices = {"hybrid": (v + t) / 2, "temporal": t, "visual": v}
        if params:
            ix = permutation(k)
            matrices["shuffled"] = (v[np.ix_(ix, ix)] + t) / 2
        rankings = {}
        for m, mat in matrices.items():
            weights = [params["hybrid" if m == "shuffled" else m]] if params else GRID
            rankings[m] = select(s, regularize(mat), weights, 32 if params else 16)
        if params:
            rankings = {m: r[:, 0] for m, r in rankings.items()}
            rankings["raw"] = np.argsort(-s, kind="stable")[:, :32]
            rankings["nms"] = np.array([suppress(x, list(range(192))) for x in s])
        for i, u in enumerate(us):
            yield u, k, ts, {m: r[i] for m, r in rankings.items()}


def train(stream, labels):
    seen = set()
    totals = {m: np.zeros(len(GRID), dtype=int) for m in METHODS}
    for u, k, t, r in candidates(stream):
        g = labels[u]
        assert g["clip"] == k and u not in seen
        seen.add(u)
        pos = (t >= g["lo"]) & (t < g["hi"])
        for m, rank in r.items():
            totals[m] += pos[rank].any(axis=1)
    assert seen == set(labels) and len(seen) == 1067
    return {
        "grid": GRID,
        "hits": {m: z.tolist() for m, z in totals.items()},
        "weights": {m: GRID[int(z.argmax())] for m, z in totals.items()},
    }


def analyze(selection, labels, ref):
    rows = []
    for u, item in selection.items():
        if u not in labels:
            continue
        g = labels[u]
        assert item["clip"] == g["clip"]
        t = np.array(item["times"])
        pos = (t >= g["lo"]) & (t < g["hi"])
        hit = {}
        for m, rank in item["ranks"].items():
            assert len(set(rank)) == len(rank)
            hit[m] = int(pos[rank[:16]].any())
            if m != "nms":
                for c in CUTS:
                    hit[m + str(c)] = int(pos[rank[:c]].any())
        assert ref[u] == hit["raw"]
        rows.append({"key": g["video"], "uid": u, "ok": hit})
    assert len(rows) == len(ref)
    tests = {
        k: contrast(rows, {"hybrid": 1, k: -1})
        for k in ["raw", "temporal", "visual", "shuffled", "nms"]
    }
    passed = {
        k: v["ci_pp"][0] > 0 and v["video_sign_flip_p"] < 0.05 for k, v in tests.items()
    }
    return {
        "counts": {k: sum(r["ok"][k] for r in rows) for k in rows[0]["ok"]},
        "tests": tests,
        "passed": passed,
        "rows": rows,
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    tr, val, lv = [ROOT / plan[m] for m in ("train", "val", "lv")]
    source = ROOT / read(val / "design.json")["input"]
    splits = read(source / "matches.json")
    assert not {r["video"] for r in splits["train"]} & {
        r["video"] for r in splits["val"]
    }
    model = train(banks(tr, True), {g["id"]: g for g in splits["train"]})
    write(root / "fit.json", model)
    print(model, flush=True)
    result = {}
    for tag, stream, n in [("nlq", banks(val, False), 444), ("lv", lv_banks(lv), 1096)]:
        chosen = {}
        for u, k, t, r in candidates(stream, model["weights"]):
            assert u not in chosen
            chosen[u] = {
                "clip": k,
                "times": t.tolist(),
                "ranks": {m: v.tolist() for m, v in r.items()},
            }
        assert len(chosen) == n
        write(root / f"{tag}_readouts.json", chosen)
        labels = {g["id"]: g for g in splits["val"]} if tag == "nlq" else lv_labels(lv)
        previous = read((val if tag == "nlq" else lv) / "report.json")["rows"]
        ref = {
            r["uid"]: r["hits"]["W8"] if tag == "nlq" else r["ok"]["raw"]
            for r in previous
        }
        result[tag] = analyze(chosen, labels, ref)
        print(tag, result[tag]["counts"], flush=True)
    run_qa = all(r["passed"]["raw"] for r in result.values())
    visual = run_qa and all(r["passed"]["temporal"] for r in result.values())
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "run_qa": run_qa,
            "visual_supported": visual,
            "model": model,
            **result,
        },
    )
    print("QA", run_qa, "visual", visual)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
