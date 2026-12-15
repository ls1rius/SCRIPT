"""Signed order preference versus sign-invariant answer sensitivity."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_direction_decode import DESIGN as PRIOR
from script.audit_direction_decode import (
    GROUPS,
    RULES,
    lv_inputs,
    normalized,
    read,
    reader,
    source,
    video_interval,
    write,
)

DESIGN = "45f530921904b44ce82b8fc38289ca40a89bc2170c7a0c0126cf35a713fa88de"


def signed(scores, correct, orders):
    v = np.asarray(scores, float)
    if (
        v.ndim != 3
        or v.shape != (2, len(correct), v.shape[-1])
        or not np.isfinite(v).all()
        or len(correct) not in (1, 2)
    ):
        raise ValueError("invalid input")
    y = np.asarray(correct)
    k = v.shape[-1]
    if k not in (2, 4, 6) or k > orders or y.min() < 0 or y.max() >= k:
        raise ValueError("invalid letters")
    delta = v[0] - v[1]
    margin = (delta[np.arange(len(y)), y] - delta.mean(1)) * k / (k - 1)
    rule = RULES[orders]
    out = {"centered": float(margin.mean()), "options": k}
    for key, d in [("max", delta), ("min", -delta)]:
        top = np.zeros((len(y), orders), bool)
        top[:, :k] = d.max(axis=1)[:, None] - d <= 1e-5
        pick = rule[np.arange(len(rule)), top[:, rule].argmax(2)]
        ok = pick == y[:, None]
        out[key] = float(ok.mean())
        out[key + "_both"] = float(ok.all(0).mean())
        out[key + "_first"] = float(ok[:, 0].mean())
    out["signed"] = out["max"] - out["min"]
    out["extreme"] = (out["max"] + out["min"]) / 2 - 1 / k
    return out


def stats(rows):
    keys = [r["key"] for r in rows]
    result = {"n": len(keys), "clusters": len(set(keys))}
    for a in ("signed", "centered", "extreme", "max", "min", "max_both", "min_both"):
        v = video_interval(keys, [r[a] for r in rows])
        del v["per_video_sum"]
        result[a] = v
    return result


def twin(root):
    result = []
    for g in GROUPS:
        reader.clean.verify(root / g)
        _, ids, meta = source(root, g)
        cases = read(root / g / "cases.json")
        for pair in ids:
            m = meta[pair]
            y = ["ABCDEF".index(m["answer_" + b]) for b in "ab"]
            seq = []
            for br in "AB":
                u = pair + "_" + br
                q = cases[u]
                t = q["arms"]["N"]
                assert q["arms"]["B"] == t[:1] + t[-2:0:-1] + t[-1:]
                assert all(q[x] == m[x] for x in ("question", "options"))
                z = read(root / g / "shards/s0" / (u + ".json"))
                seq.append([z[a]["raw"] for a in ["N", "B"]])
            result.append(
                {
                    "id": pair,
                    "key": normalized(m),
                    **signed(np.swapaxes(seq, 0, 1), y, 6),
                }
            )
    assert len(result) == 350
    return result


def lv(root):
    inputs, sources = lv_inputs(root)
    result = {m: [] for m in ["7b", "32b", "projected"]}
    for d in sorted(root.glob("qa-*")):
        reader.clean.verify(d)
        for k, qs in read(d / "queries.json").items():
            assert inputs[k] == qs
            _, s = sources[k]
            labels = read(s / "evaluation.json")
            for u, q in qs.items():
                gold = "ABCD".index(labels[u]["answer"])
                for m, rows in result.items():
                    a, src = ("natural", s) if m == "7b" else ("matched", d)
                    z = read(src / "shards/s0" / (u + ".json"))
                    names = [a, "middle_rev"]
                    assert all(
                        z[tag]["presentation"]
                        == q["views"][tag if tag != a else "matched"]
                        for tag in names
                    )
                    field = "projected" if m == "projected" else "raw"
                    r = signed([[z[tag][field]] for tag in names], [gold], 4)
                    rows.append({"key": k, "id": u, **r})
    assert all(len(x) == 1274 for x in result.values())
    return result


def run(out):
    assert reader.sha(out / "design.json") == DESIGN
    prior = ROOT / read(out / "design.json")["prior"]
    assert reader.sha(prior / "design.json") == PRIOR
    old = read(prior / "report.json")
    cfg = read(prior / "design.json")
    raw = lv(ROOT / cfg["lv"])
    tests = {m: stats(rows) for m, rows in raw.items()}
    for m in ("7b", "32b"):
        assert np.isclose(tests[m]["max"]["mean"], old["lv"][m]["mean"]["direction"])
    main = all(
        tests[m][a]["ci"][0] > 0 for m in ("7b", "32b") for a in ("signed", "centered")
    )
    t = twin(ROOT / cfg["twin"])
    by = {
        k: stats(r)
        for k, r in [
            ("all", t),
            ("binary", [a for a in t if a["options"] == 2]),
            ("multi", [a for a in t if a["options"] > 2]),
        ]
    }
    assert np.isclose(
        by["all"]["max_both"]["mean"], old["twin"]["all"]["both"]["mean"]["direction"]
    )
    assert np.isclose(
        by["all"]["max"]["mean"], old["twin"]["all"]["single"]["mean"]["direction"]
    )
    write(
        out / "report.json",
        {
            "at": reader.now(),
            "primary": main,
            "twin": by,
            "lv": tests,
            "rows": {**raw, "twin": t},
        },
    )
    print("primary", main)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
