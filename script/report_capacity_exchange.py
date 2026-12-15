"""Estimate hit-vs-control effects and a two-group decomposition including interactions."""

import argparse
import itertools
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_mid_origins import analyze
from script.audit_order_readers import sign_flip
from script.run_capacity_exchange import DESIGN, inputs, read, reader, write
from script.run_equal_ties import tied
from script_core.capacity_exchange import effects
from script_core.order_cross import video_interval

ARMS = ("mt", "mp", "ht", "hp")
PRIORITIES = list(itertools.permutations(range(4)))


def test(rows, values):
    values = np.asarray(values, float)
    if not np.isin(2 * values, np.arange(-8, 9)).all():
        raise ValueError("expected half-question units")
    keys = [r["key"] for r in rows]
    clusters = defaultdict(int)
    for k, d in zip(keys, values, strict=True):
        clusters[k] += int(d * 2)
    iv = video_interval(keys, 100 * values)
    del iv["per_video_sum"]
    iv.update(
        net=float(values.sum()),
        p=sign_flip(np.asarray(list(clusters.values()))),
        hist={str(float(k)): v for k, v in Counter(values).items()},
    )
    return iv


def contrast(row, priority):
    def correct(a):
        return int(next(j for j in priority if j in row["tops"][a]) == row["gold"])

    return (correct("mt") - correct("mp") + correct("ht") - correct("hp")) / 2


def summarize(rows, detail=False):
    result = {
        "n": len(rows),
        "totals": {m: sum(r["ok"][m] for r in rows) for m in ("h", "m", *ARMS)},
    }
    for k in rows[0]["effects"]:
        result[k] = test(rows, [r["effects"][k] for r in rows])
    s = result["specific"]
    result["passed"] = s["ci"][0] > 0 and s["p"] < 0.05
    assert s["net"] == result["target"]["net"] - result["placebo"]["net"]
    if detail:
        result["projected"] = test(rows, [r["fp"] for r in rows])
        v = [sum(contrast(r, p) for r in rows) for p in PRIORITIES]
        assert v[0] == s["net"]
        result["priorities"] = {
            "min": min(v),
            "max": max(v),
            "positive": sum(a > 0 for a in v),
        }
    return result


def row_from(data, meta, ref, gold):
    y = gold["gold"]
    tops = {m: tied(data[m]["raw"]) for m in ARMS}
    base = ref["ok"]
    h, m = ("matched", "mid") if meta["gain"] else ("mid", "matched")
    correct = {
        "h": base[h],
        "m": base[m],
        **{a: int(min(t) == y) for a, t in tops.items()},
    }
    dif = effects(hit=correct["h"], miss=correct["m"], **{k: correct[k] for k in ARMS})
    fp = [int(np.argmax(data[k]["projected"]) == y) for k in ARMS]
    return {
        **meta,
        "uid": ref["uid"],
        "origin": ref["origin"],
        "short": ref["short"],
        "clock": ref["clock"],
        "tops": tops,
        "ok": correct,
        "gold": y,
        "effects": dif,
        "fp": (fp[0] - fp[1] + fp[2] - fp[3]) / 2,
    }


def check(root, mode, partial=False):
    banks, queries, meta, _ = inputs(root)
    d = root / mode
    reader.clean.verify(d)
    assert read(d / "queries.json") == queries and read(root / "selection.json") == meta
    assert reader.sha(d / "design.json") == DESIGN
    assert read(d / "protocol.json")["model"] == str(
        reader.MODEL_7B if mode == "7b" else reader.MODEL
    )
    folder = d / "shards/s0"
    gate = read(folder / "gate.json")
    assert gate["delta"] <= 0.05
    refgate = read(d / "reference.json")
    completed = read(folder / "progress.json")["completed"]
    if not partial:
        assert read(d / "control/queue_status.json")[
            "state"
        ] == "complete" and completed == len(meta)
    found = {}
    for key, qs in queries.items():
        assert (d / "banks" / key).resolve() == banks[key]
        for u, q in qs.items():
            if len(found) >= completed:
                break
            z = read(folder / (u + ".json"))
            assert (
                list(z) == list(q["views"])
                and len({x["tokens"] for x in z.values()}) == 1
            )
            for m, x in z.items():
                assert x["presentation"] == q["views"][m] and x["image_tokens"] == 1344
                assert (
                    tied(x["raw"]) == tied(x["original"])
                    and x["original"] == x["roundtrip"]
                    and np.isfinite(x["projected"]).all()
                )
            if "matched" in z:
                assert u == gate["uid"] == refgate["uid"]
                assert (
                    np.max(np.abs(np.subtract(refgate["raw"], z["matched"]["raw"])))
                    <= 0.05
                )
            found[u] = z
    assert completed == len(found)
    return found, meta


def report(root, mode):
    data, meta = check(root, mode)
    refs = analyze(root, mode)
    mid = ROOT / read(root / "design.json")["mid"]
    old = {r["uid"]: r for r in read(mid / (mode + "_report.json"))["rows"]}
    rows = []
    residual = 0
    for r in refs:
        u = r["uid"]
        if u not in meta:
            assert r["origin"] not in ("new_hit", "found", "lost")
            residual += r["ok"]["matched"] - r["ok"]["mid"]
            continue
        z = meta[u]
        assert (
            r["key"] == z["key"]
            and r["origin"] in ("new_hit", "found", "lost")
            and z["gain"] == (r["origin"] != "lost")
        )
        rows.append(row_from(data[u], z, r, old[u]))
    assert len(rows) == 183
    groups = {
        "all": rows,
        "gain": [r for r in rows if r["gain"]],
        "lost": [r for r in rows if not r["gain"]],
        "fixed": [r for r in rows if r["shift"] == 0],
        "one": [r for r in rows if r["n"] == 1],
        "short": [r for r in rows if r["short"]],
        "clock": [r for r in rows if r["clock"]],
        "no_clock": [r for r in rows if not r["clock"]],
    }
    res = {k: summarize(g, k == "all") for k, g in groups.items()}
    cap = {
        k: test(rows, [r["effects"][k] * (1 if r["gain"] else -1) for r in rows])
        for k in ("target", "rest", "total", "placebo", "specific")
    }
    assert cap["total"]["net"] == cap["target"]["net"] + cap["rest"]["net"]
    overall = sum(r["ok"]["matched"] - r["ok"]["mid"] for r in refs)
    assert overall == cap["total"]["net"] + residual
    write(
        root / (mode + "_report.json"),
        {
            "at": reader.now(),
            "stats": res,
            "capacity": cap,
            "residual": residual,
            "overall": overall,
            "rows": rows,
        },
    )
    print(mode, res["all"]["specific"], flush=True)


def combine(root):
    a, b = [read(root / (m + "_report.json")) for m in ("7b", "32b")]
    delta = []
    for x, y in zip(a["rows"], b["rows"], strict=True):
        assert all(x[k] == y[k] for k in ("uid", "key", "gold", "t", "c", "p", "gain"))
        delta.append(y["effects"]["specific"] - x["effects"]["specific"])
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "difference_32_minus_7": test(a["rows"], delta),
            "both_passed": all(r["stats"]["all"]["passed"] for r in [a, b]),
        },
    )


def watch(root):
    mid = ROOT / read(root / "design.json")["mid"]
    pending = {"7b", "32b"}
    while pending:
        for m in sorted(pending):
            f = mid / (m + "_report.json")
            if f.exists() and not (root / (m + "_origins.json")).exists():
                analyze(root, m)
            status = read(root / m / "control/queue_status.json")["state"]
            if status == "failed":
                raise RuntimeError(m)
            if f.exists() and status == "complete":
                report(root, m)
                pending.remove(m)
        if pending:
            time.sleep(15)
    combine(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--mode", choices=["7b", "32b", "both", "watch", "check"], required=True
    )
    a = p.parse_args()
    root = a.out.resolve()
    if a.mode == "watch":
        watch(root)
    elif a.mode == "both":
        combine(root)
    elif a.mode == "check":
        print(len(check(root, "7b", True)[0]))
    else:
        report(root, a.mode)
