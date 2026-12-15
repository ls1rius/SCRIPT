"""Post-hoc paired scale-by-order analysis. Hold images, labels and clocks fixed."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_direction import audit
from script.run_online_pilot import read, write


def check_inputs(small, large, arms):
    left, right = [read(root / "cases.json") for root in (small, large)]
    assert set(left) == set(right)
    a, b = [read(root / "frozen_hashes.json") for root in (small, large)]
    for f in ["pilot.json", "meta/data.jsonl"] + [f"frames/{k}.npy" for k in left]:
        assert a[f] == b[f]
    for k, x in left.items():
        y = right[k]
        for field in ["times", "options", "question"]:
            assert x[field] == y[field]
        for arm in arms:
            seq = x["arms"][arm]
            assert seq == y["arms"][arm]
            assert x["clock"].get(arm, seq) == y["clock"].get(arm, seq)


def sign_flip(d):
    """Exact two-sided null, keeping the magnitude of each pair's contrast."""
    counts = Counter({0: 1})
    for weight in map(int, abs(d)):
        if weight:
            updated = Counter()
            for val, count in counts.items():
                updated[val + weight] += count
                updated[val - weight] += count
            counts = updated
    threshold = abs(int(sum(d)))
    return sum(c for s, c in counts.items() if abs(s) >= threshold) / sum(
        counts.values()
    )


def difference(d, draws):
    w = int((d > 0).sum())
    l = int((d < 0).sum())
    result = {
        "pp": float(d.mean() * 100),
        "net": int(d.sum()),
        "positive_pairs": w,
        "negative_pairs": l,
        "bootstrap_95pp": np.quantile(
            d[draws].mean(axis=1) * 100, [0.025, 0.975]
        ).tolist(),
    }
    result["sign_flip_p"] = sign_flip(d)
    if np.all(abs(d) <= 1):
        assert np.isclose(
            result["sign_flip_p"], binomtest(w, w + l).pvalue if w + l else 1
        )
    return result


def run(groups, forward, reverse):
    data = [[], []]
    strata = []
    rng = np.random.default_rng(1213)
    for small, large in groups:
        check_inputs(small, large, [forward, reverse])
        start = len(data[0])
        for records, root in zip(data, (small, large)):
            records.extend(audit(root, forward, reverse)["rows"])
        stop = len(data[0])
        assert stop == len(data[1])
        strata.append(rng.integers(start, stop, size=(20000, stop - start)))
    assert [r["pair"] for r in data[0]] == [r["pair"] for r in data[1]]
    n = len(data[0])
    assert len({r["pair"] for r in data[0]}) == n
    draws = np.concatenate(strata, axis=1)
    before, after = [
        np.array([[int(r[t] == "correct") for r in rows] for rows in data])
        for t in ["before", "after"]
    ]
    u, v = before - after
    return {
        "pairs": n,
        "order_7b": difference(u, draws),
        "order_32b": difference(v, draws),
        "scale_natural": difference(before[1] - before[0], draws),
        "scale_reversed": difference(after[1] - after[0], draws),
        "scale_by_order": difference(v - u, draws),
        "both_positive": int(((u > 0) & (v > 0)).sum()),
        "both_correct_to_inverted": sum(
            all(q["before"] == "correct" and q["after"] == "inverted" for q in pair)
            for pair in zip(*data)
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["small", "large", "out"]:
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--extra", nargs=2, type=Path)
    a = p.parse_args()
    groups = [(a.small, a.large)] + ([a.extra] if a.extra else [])
    result = {}
    for f, r in [("spread16", "reverse"), ("first8", "first8_rev")]:
        if all(
            r in read(d / "protocol.json")["arms"] for group in groups for d in group
        ):
            result[f] = run(groups, f, r)
    write(a.out, result)
    print(result)
