"""Post-hoc tie and log probability sensitivity using all fixed answer priorities."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_scores import evidence
from script.report_key8 import gather, read, reader, write
from script.report_reference_mask import contrast
from script.run_equal_ties import tied
from script_core.order_cross import video_interval


def analyze(root):
    rows, cost = gather(root)
    report = read(root / "report.json")
    assert report["complete"] and rows == report["rows"] and cost == report["cost"]
    src = Path(read(root / "gpu/protocol.json")["source"])
    arms = list(report["metrics"])
    lookup = {r["uid"]: r for r in rows}
    for j in range(3):
        part = root / f"part-{j}"
        ref = src / part.name
        old = read(ref / "archived.json")
        for uid, g in read(ref / "evaluation.json").items():
            r = lookup[uid]
            obs = read(part / "shards/s0" / (uid + ".json"))
            obs.update(old[uid])
            obs["scan5461"] = read(ref / "shards/s0" / (uid + ".json"))["compact"]
            assert g["video"] == r["key"] and "scores" not in r
            r["answer"] = g["answer"]
            r["scores"] = {a: evidence(obs[a]["raw"], g["answer"]) for a in arms}
            r["ties"] = {a: tied(obs[a]["raw"]) for a in arms}
            assert r["pred"] == {a: s["pred"] for a, s in r["scores"].items()}
    rules = {}
    bounds = {}
    for p in itertools.permutations(range(4)):
        name = "".join("ABCD"[i] for i in p)
        scored = [
            {
                "key": r["key"],
                "ok": {
                    a: "ABCD"[next(i for i in p if i in r["ties"][a])] == r["answer"]
                    for a in arms
                },
            }
            for r in rows
        ]
        rules[name] = {a: sum(x["ok"][a] for x in scored) for a in arms}
        bounds[name] = {
            k: contrast(scored, c["terms"], True)["ci_pp"]
            for k, c in report["comparisons"].items()
            if "threshold_pp" in c
        }
        if name == "ABCD":
            for key, ci in bounds[name].items():
                assert ci == report["comparisons"][key]["ci_pp"]
    assert rules["ABCD"] == {a: report["metrics"][a]["correct"] for a in arms}
    summary = {
        a: {
            "ties": sum(len(r["ties"][a]) > 1 for r in rows),
            "credit": float(np.mean([r["scores"][a]["credit"] for r in rows])),
        }
        for a in arms
    }
    effects = {}
    keys = [r["key"] for r in rows]
    for k, c in report["comparisons"].items():
        a, b = c["terms"]
        assert c["terms"] == {a: 1, b: -1}
        diffs = [x[a] - x[b] for x in rules.values()]
        d = {
            "min": min(diffs),
            "max": max(diffs),
            "positive": sum(x > 0 for x in diffs),
        }
        for name in ("credit", "logp", "brier"):
            delta = [r["scores"][a][name] - r["scores"][b][name] for r in rows]
            y = video_interval(keys, delta)
            del y["per_video_sum"]
            d[name] = y
        assert abs(np.mean(diffs) / len(rows) - d["credit"]["mean"]) < 1e-9
        if "threshold_pp" in c:
            lower = [x[k][0] for x in bounds.values()]
            d["lower_range"] = [min(lower), max(lower)]
            d["passed"] = sum(t > c["threshold_pp"] for t in lower)
        effects[k] = d
    return {
        "at": reader.now(),
        "effects": effects,
        "summary": summary,
        "rules": rules,
        "bounds": bounds,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    root = p.parse_args().out.resolve()
    x = analyze(root)
    write(root / "sensitivity.json", x)
    print(x["summary"], x["effects"])
