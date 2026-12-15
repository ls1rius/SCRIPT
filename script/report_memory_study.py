"""Blind paired evaluation, including replay integrity and resource accounting."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest


def load(p):
    return json.loads(p.read_text())


def report(out):
    from script.run_online_pilot import reader, write

    plan = load(out / "protocol.json")
    source = Path(plan.get("anchor_source", plan["source"]))
    compare_anchor = plan.get("compare_anchor", True)
    cases = load(out / "cases.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (out / "meta/data.jsonl").read_text().splitlines())
    }
    ids = load(out / "pilot.json")
    coverage = load(out / "coverage.json")
    arms = plan["arms"]
    scores = {}
    correct = {k: set() for k in arms}
    same = {k: set() for k in arms}
    predictions = {}
    anchor = 0
    max_delta = 0.0
    for i in ids:
        pair = labels[i]
        for b in "AB":
            uid = i + "_" + b
            row = load(out / "shards/s0" / f"{uid}.json")
            case = cases[uid]
            assert set(row) == set(arms)
            assert (
                case["options"] == pair["options"]
                and case["question"] == pair["question"]
            )
            assert case["times"][-1] < pair["t_query"]
            base = source / "shards/s0" / f"{uid}.json"
            if compare_anchor and base.exists():
                ref = load(base)["spread16"]
                max_delta = max(
                    max_delta,
                    max(abs(a - c) for a, c in zip(ref["raw"], row["spread16"]["raw"])),
                )
                anchor += int(
                    np.argmax(ref["raw"]) == np.argmax(row["spread16"]["raw"])
                )
            predictions[uid] = {}
            for arm, v in row.items():
                sizes = case.get("sizes", {}).get(arm, [84] * len(case["arms"][arm]))
                assert (
                    len(v["raw"]) == len(case["options"])
                    and np.isfinite(v["raw"]).all()
                )
                assert np.isclose(sum(np.exp(v["normalized"])), 1) and v[
                    "image_tokens"
                ] == sum(sizes)
                predicted = "ABCDEF"[np.argmax(v["raw"])]
                predictions[uid][arm] = predicted
                if predicted == pair["answer_" + b.lower()]:
                    correct[arm].add(uid)
            scores[uid] = row
        for arm in arms:
            if predictions[i + "_A"][arm] == predictions[i + "_B"][arm]:
                same[arm].add(i)
    if (
        compare_anchor
        and (source / "report.json").exists()
        and (anchor != len(cases) or max_delta > 0.05)
    ):
        raise ValueError(
            f"Anchor mismatch: {anchor} / {len(cases)}, max score difference {max_delta}"
        )
    hits = {
        arm: {i for i in ids if all(i + "_" + b in good for b in "AB")}
        for arm, good in correct.items()
    }
    metrics = {}
    groups = {"all": set(ids)}
    for i in ids:
        groups.setdefault(labels[i]["task"], set()).add(i)
        state = (
            "covered_by_spread"
            if all(coverage["by_branch"][i + "_" + b]["spread16"] for b in "AB")
            else "missed_by_spread"
        )
        groups.setdefault(state, set()).add(i)
    for arm, good in hits.items():
        entries = [row[arm] for row in scores.values()]
        times = [r["seconds"] for r in entries if r["seconds"] is not None]
        metrics[arm] = {
            "pairs": len(good),
            "branches": len(correct[arm]),
            "same": len(same[arm]),
            "covered": coverage["pair_total"][arm],
            "mean_tokens": mean(r["tokens"] for r in entries),
            "mean_visual_tokens": mean(r["image_tokens"] for r in entries),
            "mean_forward_s": mean(times) if times else None,
            "uncached": len(times),
        }
    comparisons = []
    for arm, ref in plan["primary"] + plan["secondary"]:
        g = len(hits[arm] - hits[ref])
        l = len(hits[ref] - hits[arm])
        comparisons.append(
            {
                "arm": arm,
                "ref": ref,
                "gains": g,
                "losses": l,
                "net": g - l,
                "p": binomtest(g, g + l).pvalue if g + l else 1.0,
            }
        )
    result = {
        "at": reader.now(),
        "complete": True,
        "method": plan["method"],
        "pairs": len(ids),
        "anchor_matches": anchor,
        "max_anchor_delta": max_delta,
        "metrics": metrics,
        "comparisons": comparisons,
        "groups": {
            name: {"n": len(group), **{a: len(group & hits[a]) for a in arms}}
            for name, group in groups.items()
        },
    }
    write(out / "predictions.json", predictions)
    write(out / "report.json", result)
    print(json.dumps(result, indent=2))
    return result
