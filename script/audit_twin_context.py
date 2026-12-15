"""Enumerate clause permutations and diagnose before/after role and redundancy."""

import sys, itertools, math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_context import read, write, reader, Ledger
import numpy as np


def run(d):
    cfg = read(d / "design.json")
    labels = read(ROOT / cfg["source"] / "audit.json")
    ledger = ROOT / cfg["ledger"]
    hashes = read(ledger / "hashes.json")
    with np.load(ledger.parents[2] / "text.npz") as z:
        features = dict(zip(z["phrases"].tolist(), z["features"].astype(float)))
    prior = read(d / "report.json")["branches"]
    scores = read(d / "read_choices.json")
    summary = {}
    by_pair = {}
    checked = 0
    for k, arms in scores.items():
        file = ledger / (k + ".bin")
        assert reader.sha(file) == hashes[k]
        bank = Ledger(file.read_bytes())
        for a, r in arms.items():
            sources = prior[k][a]["sites"]
            assert r["ids"] == sorted(set(sources) | {i + 1 for i in sources})
            for i, line in zip(r["ids"], r["scores"], strict=True):
                v = np.array(
                    [
                        1.0 if b == "1" else -1.0
                        for b in format(int.from_bytes(bank.at(i)[-1], "big"), "0768b")
                    ]
                )
                val = [
                    float(v @ features[t])
                    / math.sqrt(768)
                    / np.linalg.norm(features[t])
                    for t in r["clauses"]
                ]
                np.testing.assert_allclose(line, val, atol=1e-12, rtol=0)
            lookup = dict(zip(r["ids"], r["scores"]))

            def utility(pair):
                x, y = map(lookup.get, pair)
                return max(
                    s + t
                    for j, s in enumerate(x)
                    for h, t in enumerate(y)
                    if j != h or len(x) == 1
                )

            allpairs = list(itertools.combinations(r["ids"], 2))
            assert tuple(r["picked"]["M"]) == max(allpairs, key=utility)
            assert tuple(r["picked"]["S"]) == max(
                itertools.combinations(sorted(sources), 2), key=utility
            )
            checked += 1
            if a != "C" or not labels[k]["intervals"]:
                continue
            task = labels[k]["task"]
            g = summary.setdefault(task, Counter())
            iv = labels[k]["intervals"]
            hit = lambda p: int(all(any(lo <= i / 4 <= hi for i in p) for lo, hi in iv))
            direct = lambda p: int(any(p == (i, i + 1) for i in sources))
            # Compare against two disjoint events by excluding actual linked pairs.
            picks = dict(
                r["picked"], D=max((p for p in allpairs if not direct(p)), key=utility)
            )
            row = {m: hit(p) for m, p in picks.items()}
            row["random"] = sum(map(hit, allpairs)) / len(allpairs)
            for m, p in picks.items():
                g[m + "_hit"] += hit(p)
                g[m + "_same"] += direct(tuple(p))
                g[m + "_after_only_slots"] += sum(i not in sources for i in p)
            g["branches"] += 1
            g["eligible_after_fraction"] += sum(
                i not in sources for i in r["ids"]
            ) / len(r["ids"])
            by_pair[k] = row
    for k, v in by_pair.items():
        if k.endswith("_A"):
            for m, h in v.items():
                summary[labels[k]["task"]][m + "_both"] += h * by_pair[k[:-1] + "B"][m]
    print(checked, summary)
    write(
        d / "diagnosis.json", dict(checked=checked, summary=summary, branches=by_pair)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
