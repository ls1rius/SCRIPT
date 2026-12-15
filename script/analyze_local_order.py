"""Pair-level RGB order contrasts. Scores and slot clocks are audited before use."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, write
from script.score_history_halves import evaluate


def effects(hits):
    full = hits["spread16"]
    early = hits["early_rev"]
    late = hits["late_rev"]
    both = hits["within"]
    short = hits["first8"] - hits["first8_rev"]
    return {
        "first8_internal": short,
        "early_order_given_natural_late": full - early,
        "late_order_given_natural_early": full - late,
        "early_order_average": (full - early + late - both) / 2,
        "late_order_average": (full - late + early - both) / 2,
        "early_minus_late": late - early,
        "early_x_late": full - early - late + both,
        "late_context_change_in_early_effect": full - early - short,
    }


def analyze(root):
    protocol = read(root / "protocol.json")
    if (
        protocol["method"] != "history-local-order-v1"
        or not read(root / "report.json")["complete"]
    ):
        raise ValueError("wrong design or incomplete")
    ids = read(root / "pilot.json")
    cases = read(root / "cases.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    checks = 0
    hits = {k: [] for k in protocol["arms"]}
    for uid in ids:
        correct = []
        for side in "AB":
            key = uid + "_" + side
            case = cases[key]
            result = read(root / "shards/s0" / f"{key}.json")
            for k, stored in case["archived"].items():
                src = (
                    protocol["blocks"]
                    if k in ["within", "swap_halves"]
                    else protocol["source"]
                )
                ref = read(Path(src) / "shards/s0" / f"{key}.json")[k]
                np.testing.assert_allclose(stored["raw"], ref["raw"], atol=0, rtol=0)
                np.testing.assert_allclose(
                    result[k]["raw"], ref["raw"], atol=0.05, rtol=0
                )
                checks += 1
            ref = case["arms"]["spread16"]
            a, b = ref[:8], ref[8:]
            wanted = {
                "spread16": a + b,
                "reverse": ref[::-1],
                "swap_halves": b + a,
                "within": a[::-1] + b[::-1],
                "early_rev": a[::-1] + b,
                "late_rev": a + b[::-1],
                "first8": a,
                "first8_rev": a[::-1],
            }
            if wanted != case["arms"] or any(
                case["clock"][arm] != sorted(seq)
                or len(seq) * 84 != result[arm]["image_tokens"]
                for arm, seq in wanted.items()
            ):
                raise ValueError(key)
            correct.append(
                {
                    arm: "ABCDEF"[np.argmax(s["raw"])]
                    == labels[uid]["answer_" + side.lower()]
                    for arm, s in result.items()
                }
            )
        for arm, group in hits.items():
            group.append(int(all(v[arm] for v in correct)))
    values = {k: np.array(v, dtype=float) for k, v in hits.items()}
    diff = effects(values)
    draws = np.random.default_rng(1213).integers(len(ids), size=(20000, len(ids)))
    results = {}
    for name, d in diff.items():
        results[name] = {
            "pp": 100 * d.mean(),
            "bootstrap_95pp": np.quantile(
                100 * d[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    gains = int((diff["first8_internal"] == 1).sum())
    losses = int((diff["first8_internal"] == -1).sum())
    return {
        "pairs": len(ids),
        "verified_cached_scores": checks,
        "correct": {k: sum(v) for k, v in hits.items()},
        "short": {
            "gains": gains,
            "losses": losses,
            "p": binomtest(gains, gains + losses).pvalue if gains + losses else 1,
        },
        "localized": results,
        "block_design": evaluate(root),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    report = analyze(args.root)
    write(args.root / "local_analysis.json", report)
    print(report["correct"], report["short"])
