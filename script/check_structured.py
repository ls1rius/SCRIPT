"""Independent per-key, non-streaming audit using string actions and integer TV."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_missed_evidence import exact
from script.collect_structured import DESIGN, read, reader, write


def verify(root):
    r = read(root / "report.json")
    assert r["design"] == DESIGN and reader.sha(root / "events.json") == r["events"]
    data = read(root / "events.json")
    c = defaultdict(Counter)
    p = Counter()
    for stream in data.values():
        if stream["split"] == "train":
            for e in stream["events"]:
                c[e["verb"]][e["label"]] += 1
                p[e["label"]] += 1
    total = sum(p.values())

    def fractions(w):
        return [total * c[w][t] + p[t] for t in sorted(p)], total * (
            1 + sum(c[w].values())
        )

    def predict(w):
        v, _ = fractions(w)
        return sorted(p)[v.index(max(v))]

    def update(u, w):
        x, a = fractions(u)
        y, b = fractions(w)
        return sum(abs(i * b - j * a) for i, j in zip(x, y, strict=True)) >= a * b

    checked = {}
    for part in ("fresh", "known"):
        rows = {(v["video"], v["at"]): v for v in read(root / (part + "_queries.json"))}
        assert len(rows) == r["stats"][part]["queries"]
        counts = Counter()
        diff = Counter()
        for key, s in data.items():
            if s["split"] != part:
                continue
            by_noun = defaultdict(list)
            for i, e in enumerate(s["events"], 1):
                by_noun[e["noun"]].append((i, e))
            assert len(by_noun) <= 64
            for g in by_noun.values():
                prev = {
                    m: g[0][1]["verb"]
                    for m in (
                        "adaptive",
                        "verb",
                        "phase1",
                        "phase2",
                        "phase3",
                        "phase4",
                    )
                }
                for start in range(1, len(g) - 3, 4):
                    block = g[start : start + 4]
                    verbs = [z["verb"] for _, z in block]
                    chosen = {f"phase{j + 1}": j for j in range(4)}
                    chosen["adaptive"] = next(
                        (j for j, w in enumerate(verbs) if update(prev["adaptive"], w)),
                        3,
                    )
                    chosen["verb"] = next(
                        (j for j, w in enumerate(verbs) if prev["verb"] != w), 3
                    )
                    for j, (i, z) in enumerate(block[:-1]):
                        v = rows.pop((key, i))
                        assert (
                            v["stop"] == block[-1][0]
                            and v["label"] == z["label"]
                            and v["observed_verb"] == verbs[j]
                        )
                        for m, t in chosen.items():
                            stored = verbs[t] if t <= j else prev[m]
                            assert v[m] == (predict(stored) == z["label"])
                            assert v[m + "_exact"] == (stored == verbs[j])
                            counts[m] += v[m]
                        diff[key] += v["adaptive"] - v[r["selected"]]
                    prev = {m: verbs[t] for m, t in chosen.items()}
        assert not rows
        for m, v in counts.items():
            assert v == r["stats"][part]["counts"][m]
        prob = exact(list(diff.values()))
        assert prob == r["stats"][part]["tests"][r["selected"]]["p"]
        checked[part] = {"n": r["stats"][part]["queries"], "p": prob, "counts": counts}
    write(
        root / "checked.json",
        {"source": reader.sha(root / "report.json"), "checked": checked},
    )
    print(checked, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args().out.resolve())
