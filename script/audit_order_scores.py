"""After a complete cohort, compare hard and continuous order effects by whole video."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.run_online_pilot import read, reader, write
from script_core.order_cross import score, video_interval

ARMS = ["natural", "middle_rev", "high16"]


def evidence(raw, letter):
    sc = score(raw, letter)
    z = np.array(raw, float)
    y = "ABCD".index(letter)
    z -= z.max()
    p = np.exp(z) / np.exp(z).sum()
    g = np.arange(4) == y
    sc.update(
        accuracy=int(sc["pred"] == letter),
        credit=float(z[y] == 0) / sc["ties"],
        margin=float(z[y] - z[~g].max()),
        prob=float(p[y]),
        brier=float(np.sum((p - g) ** 2)),
        confidence=float(p.max()),
    )
    return sc


def tab(rows):
    return {
        "n": len(rows),
        "videos": len({r["key"] for r in rows}),
        "correct": {a: sum(r["ok"][a] for r in rows) for a in ARMS},
        "gain": sum(r["ok"]["natural"] and not r["ok"]["middle_rev"] for r in rows),
        "loss": sum(not r["ok"]["natural"] and r["ok"]["middle_rev"] for r in rows),
    }


def analysis(study, part):
    if part == "test" and read(study / "status.json")["state"] != "complete":
        raise ValueError("no partial results")
    parent = study / "dev" if part == "dev" else study
    obj = read(parent / "report.json")
    n, v = (275, 20) if part == "dev" else (1274, 83)
    assert obj["complete"] and obj["all"]["n"] == n
    rows = {x["uid"]: x for x in obj["rows"]}
    assert (
        len(obj["rows"]) == len(rows) == n
        and len({x["key"] for x in rows.values()}) == v
    )
    for d in [parent] if part == "dev" else sorted((study / "test").glob("batch-*")):
        reader.clean.verify(d)
        labels = read(d / "evaluation.json")
        for uid, gold in labels.items():
            r = rows[uid]
            assert r["key"] == gold["video"] and "scores" not in r
            s = read(d / "shards/s0" / (uid + ".json"))
            a, b = [s[k]["presentation"] for k in ARMS[:2]]
            assert len(a) == 16 and s["high16"]["times"] == a == sorted(set(a))
            assert b == a[:1] + a[-2:0:-1] + a[-1:]
            r["label"] = gold["answer"]
            r["scores"] = {k: evidence(s[k]["raw"], gold["answer"]) for k in ARMS}
            for k, m in r["scores"].items():
                assert r["ok"][k] == m["accuracy"] and r["pred"][k] == m["pred"]
    keys = [r["key"] for r in rows.values()]
    result = {"at": reader.now(), "part": part, "metrics": {}, "comparisons": {}}
    fields = [
        "accuracy",
        "credit",
        "centered",
        "margin",
        "logp",
        "prob",
        "brier",
        "confidence",
        "gap",
    ]
    vals = {
        a: {k: np.array([r["scores"][a][k] for r in rows.values()]) for k in fields}
        for a in ARMS
    }
    for a, c in vals.items():
        result["metrics"][a] = {
            **{k: float(u.mean()) for k, u in c.items()},
            "ties": int((c["gap"] == 0).sum()),
        }
    for b in ARMS[1:]:
        result["comparisons"][b] = {}
        for k in fields:
            delta = vals["natural"][k] - vals[b][k]
            stats = video_interval(keys, delta)
            del stats["per_video_sum"]
            result["comparisons"][b][k] = stats
        flips = [r for r in rows.values() if r["ok"]["natural"] != r["ok"][b]]
        result["comparisons"][b]["flips"] = {
            "n": len(flips),
            "tie": sum(
                min(r["scores"][k]["gap"] for k in ["natural", b]) == 0 for r in flips
            ),
            "median_max_gap": float(
                np.median(
                    [max(r["scores"][k]["gap"] for k in ["natural", b]) for r in flips]
                )
            )
            if flips
            else None,
        }
    for k in ["label", "temporal", "clock", "stage"]:
        result[k] = {
            str(x): tab([r for r in rows.values() if r[k] == x])
            for x in sorted({r[k] for r in rows.values()})
        }
    result["types"] = {
        t: tab([r for r in rows.values() if t in r["types"]])
        for t in sorted({t for r in rows.values() for t in r["types"]})
    }
    result["rows"] = list(rows.values())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["dev", "test"])
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = analysis(a.study, a.part)
    write(a.out / (a.part + ".json"), data)
    print(data["metrics"], data["comparisons"])
