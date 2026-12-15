"""Two encoders at read time. Same archive and fixed number of returned frames."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_compact_eva import read, reader, source, write
from script.report_reference_mask import contrast
from script_core.capacity_curve import rotate

DESIGN = "2574c8f0daab8a3f1535cbb514a59735f08b0c1f8259e1b998a4de505d8c2b01"
METHODS = ("clip", "eva", "z", "rank")


def ranking(clip, eva):
    z = np.asarray([clip, eva], float)
    if z.shape != (2, 192) or not np.isfinite(z).all() or np.any(z.std(1) == 0):
        raise ValueError("invalid or constant scores")
    order = np.argsort(-z, axis=1, kind="stable")
    ranks = np.argsort(order, axis=1)
    norm = ((z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)).mean(0)
    return {
        "clip": order[0],
        "eva": order[1],
        "z": np.argsort(-norm, kind="stable"),
        "rank": np.lexsort((np.arange(192), ranks.max(0), ranks.min(0))),
    }


def row(k, u, orders, other, ts, bounds):
    lo, hi = bounds
    ranks = {}
    for margin in (0, 90):
        in_range = (ts >= lo - margin) & (ts < hi + margin)
        ranks[str(margin)] = {
            tag: int(np.flatnonzero(in_range[o])[0] + 1) if in_range.any() else 193
            for prefix, d in [("", orders), ("rot_", other)]
            for name, o in d.items()
            for tag in [prefix + name]
        }
    overlap = len(set(orders["clip"][:16]) & set(orders["eva"][:16]))
    return {
        "key": k,
        "uid": u,
        "short": 1 <= hi - lo <= 60,
        "overlap": overlap,
        "ranks": ranks,
    }


def collect(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "retrieval.json") == cfg["retrieval_sha"]
    old = {a["uid"]: a for a in read(src / "retrieval.json")["rows"]}
    data = source(src)
    ledger = read(src / "ledger.json")
    out = []
    for i in range(3):
        qa = src / f"qa-{i}"
        reader.clean.verify(qa)
        labels = read(data / f"part-{i}" / "evaluation.json")
        for k, qs in read(qa / "queries.json").items():
            paths = [
                src / "encoder/shards/s0" / (k + "." + name + ".json")
                for name in METHODS[:2]
            ]
            assert [reader.sha(p) for p in paths] == ledger[k]["sha"]
            c, e = map(read, paths)
            assert c["uids"] == e["uids"] == list(qs) and c["times"] == e["times"]
            ts = np.asarray(c["times"])
            ranks = {
                u: ranking(a, b)
                for u, a, b in zip(qs, c["scores"], e["scores"], strict=True)
            }
            donor = rotate(k, list(qs))
            for u, q in qs.items():
                r = ranks[u]
                for a in METHODS[:2]:
                    assert np.array_equal(ts[np.sort(r[a][:16])], q["views"][a])
                if labels[u]["bounds"]:
                    t = row(k, u, r, ranks[donor[u]], ts, labels[u]["bounds"])
                    assert t["overlap"] == old[u]["shared"]
                    for margin, v in t["ranks"].items():
                        assert all(
                            (v[m] <= 16) == hit
                            for m, hit in old[u]["location"][margin].items()
                        )
                    out.append(t)
    assert len(out) == len({r["uid"] for r in out}) == 1262
    return out


def stats(rows, m, k):
    ready = []
    for r in rows:
        ok = {a: int(n <= k) for a, n in r["ranks"][m].items()}
        ok["union"] = ok["clip"] | ok["eva"]
        ready.append({"key": r["key"], "ok": ok})
    counts = {a: sum(r["ok"][a] for r in ready) for a in ready[0]["ok"]}
    transitions = {}
    for a in ["z", "rank"]:
        inside = {}
        for r in ready:
            v = r["ok"]
            code = str(v["clip"]) + str(v["eva"])
            pair = inside.setdefault(code, [0, 0])
            pair[0] += v[a]
            pair[1] += 1
        transitions[a] = inside
    res = {"n": len(rows), "counts": counts, "source_transitions": transitions}
    if k == 16:
        res["tests"] = {
            a + "_" + b: contrast(ready, {a: 1, b: -1})
            for a in ("z", "rank")
            for b in METHODS[:2]
        }
        res["matched"] = {a: contrast(ready, {a: 1, "rot_" + a: -1}) for a in METHODS}
    return res


def run(root):
    rows = collect(root)
    short = [r for r in rows if r["short"]]
    assert len(short) == 900
    result = {
        tag: {m: {str(k): stats(rs, m, k) for k in (8, 16, 32)} for m in ("0", "90")}
        for tag, rs in [("short", short), ("all", rows)]
    }
    main = result["short"]["0"]["16"]
    passed = all(
        main["tests"]["z_" + a]["ci_pp"][0] > 0
        and main["tests"]["z_" + a]["video_sign_flip_p"] < 0.05
        for a in METHODS[:2]
    )
    write(
        root / "report.json",
        {"at": reader.now(), "passed": passed, "metrics": result, "rows": rows},
    )
    print(passed, main["counts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
