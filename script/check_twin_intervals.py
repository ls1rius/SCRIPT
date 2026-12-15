"""Diagnostic only. Interval labels never enter a deployed reader or writer."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_ledger import (
    metadata,
    read,
    write,
    reader,
    paired,
    metrics,
    normalized,
    split,
    Ledger,
)
from script.check_twin_blocks import stream


def diagnostic(state, windows, text=None):
    n = state.n
    rows = [state.at(i) for i in range(n)]
    times = np.array([x[1] for x in rows])
    assert windows and all(a <= b for a, b in windows)
    mask = np.array([(times >= a) & (times <= b) for a, b in windows])
    half = list(range((n + 1) // 2))
    live = list(dict(state.slots()))
    selections = dict(
        full=list(range(n)),
        early=half,
        live=live,
        early_live=[i for i in live if i in half],
    )
    blocks = list(stream(rows))
    for a in ("p0", "action", "novel"):
        selections[a] = [x[a][0] for x in blocks]
    coverage = {}
    for name, idx in selections.items():
        covered = mask[:, idx].any(axis=1)
        coverage[name] = dict(
            any=int(covered.any()),
            all=int(covered.all()),
            hits=int(covered.sum()),
            reads=len(idx),
        )
    ids = np.flatnonzero(mask.any(axis=0))
    scores = {}
    if text is not None:
        x = (
            np.unpackbits(
                np.frombuffer(b"".join(row[-1] for row in rows), np.uint8).reshape(
                    n, -1
                ),
                axis=1,
            ).astype(float)
            * 2
            - 1
        )
        for a, idx in dict(
            oracle=ids, shift=(ids + n // 2) % n, last=np.arange(n - len(ids), n)
        ).items():
            scores[a] = (
                (x[idx].mean(axis=0) @ text.T).tolist()
                if len(idx)
                else [0.0] * len(text)
            )
    return dict(intervals=windows, ids=ids.tolist(), coverage=coverage, scores=scores)


def run(root):
    assert (
        reader.sha(root / "interval_design.txt")
        == "3b6b9d28c51d01c7abee006d0ac96ee29077545524a7d07f0b8bd3e1000a6602"
    )
    folder = root / "gpu/shards/s0"
    hashes = read(folder / "hashes.json")
    with np.load(root / "text.npz") as z:
        vec = dict(zip(z["phrases"].tolist(), z["features"], strict=True))
    rows = []
    for uid, q in metadata(root).items():
        ev = q["evidence_intervals"]
        if not ev:
            continue
        text = np.stack([vec[x[0]] for x in split(q)]) if q["task"] == "HSR" else None
        branches = []
        for b in "AB":
            k = uid + "_" + b
            path = folder / (k + ".bin")
            assert reader.sha(path) == hashes[k]
            branches.append(diagnostic(Ledger(path.read_bytes()), ev[b], text))
        r = dict(
            uid=uid,
            stem=normalized(q),
            task=q["task"],
            branches=branches,
            equal=ev["A"] == ev["B"],
        )
        y, w = ["ABCDEF".index(q["answer_" + a]) for a in "ab"]
        for a in branches[0]["scores"]:
            v, t = [b["scores"][a] for b in branches]
            result, _ = metrics(v, t, y, w)
            result["individual"] = sum(
                int(x[i] == max(x)) / x.count(max(x)) for x, i in [(v, y), (t, w)]
            )
            r[a] = result
        rows.append(r)
    stats = {}
    for task, n in [("HSR", 68), ("EOR", 55)]:
        sub = [r for r in rows if r["task"] == task]
        assert len(sub) == n
        bs = [b for r in sub for b in r["branches"]]
        stats[task] = dict(
            pairs=n,
            equal=sum(r["equal"] for r in sub),
            windows=sum(len(b["intervals"]) for b in bs),
            coverage={
                a: {
                    f: sum(b["coverage"][a][f] for b in bs)
                    for f in ("any", "all", "hits", "reads")
                }
                for a in bs[0]["coverage"]
            },
        )
        print(task, stats[task])
        if task == "HSR":
            for key in ["common_rule", "assignment", "individual"]:
                totals = {
                    a: sum(r[a][key] for r in sub) for a in ["oracle", "shift", "last"]
                }
                tests = {
                    a: paired(
                        [r["stem"] for r in sub],
                        [
                            (r["oracle"][key] - r[a][key])
                            / (2 if key == "individual" else 1)
                            for r in sub
                        ],
                    )
                    for a in ("shift", "last")
                }
                stats[task][key] = dict(totals=totals, tests=tests)
                print(key, totals, [d["sign_p"] for d in tests.values()])
    write(root / "intervals.json", dict(at=reader.now(), stats=stats, rows=rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
