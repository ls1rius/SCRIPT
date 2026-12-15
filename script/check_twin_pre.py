"""Select one record per four arrivals, allowing at most one extra arrival of latency."""

from pathlib import Path
import sys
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
    score,
    examine,
)

HASH = "b9f96080ee7f2e0e684bcd994fe9370b42e17afa4bf67ffa76877d15d5e61088"


def positions(keys):
    block = []
    last = None
    for i, x in enumerate(keys):
        jump = 0 if last is None else (last ^ x).bit_count()
        if len(block) == 4:
            yield choose(i - 4, block, jump)
            block = []
        block.append(jump)
        last = x
    if len(block) == 4:
        yield choose(i - 3, block, 0)


def choose(start, d, next_jump):
    after = d[1:] + [next_jump]
    j = d.index(max(d))
    out = dict(
        incoming=j,
        outgoing=after.index(max(after)),
        minimum=d.index(min(d)),
        previous=(j - 1) % 4,
    )
    out.update({f"p{n}": n for n in range(4)})
    return {k: v + start for k, v in out.items()}


def run(root):
    assert reader.sha(root / "pre_design.txt") == HASH
    ref = {r["uid"]: r for r in read(root / "blocks.json")["rows"]}
    d = root / "gpu/shards/s0"
    hashes = read(d / "hashes.json")
    with np.load(root / "text.npz") as z:
        vec = dict(zip(z["phrases"].tolist(), z["features"], strict=True))
    rows = []
    for uid, q in metadata(root).items():
        r = dict(uid=uid, task=q["task"], stem=normalized(q), coverage={}, accuracy={})
        branches = []
        for j, b in enumerate("AB"):
            k = uid + "_" + b
            path = d / (k + ".bin")
            assert reader.sha(path) == hashes[k]
            state = Ledger(path.read_bytes())
            times = [state.at(i)[1] for i in range(state.n)]
            keys = [int.from_bytes(state.at(i)[4], "big") for i in range(state.n)]
            x = examine(state)["full"]
            complete = list(positions(iter(keys)))
            early = list(positions(iter(keys[: len(x)])))
            assert len(complete) == len(keys) // 4 and len(early) == len(x) // 4
            vals = {}
            for a in complete[0]:
                ids = [v[a] for v in early]
                vals[a] = score(q, vec, x[ids])
                if a == "incoming":
                    item = ref[uid]["branches"][j]["novel"]
                    assert ids == item["ids"] and vals[a] == item["scores"]
                if q["evidence_intervals"]:
                    ev = q["evidence_intervals"][b]
                    hit = all(
                        any(lo <= times[v[a]] <= hi for v in complete) for lo, hi in ev
                    )
                    r["coverage"][a] = r["coverage"].get(a, 0) + hit / 2
            branches.append(vals)
        y, w = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        for a in vals:
            r["accuracy"][a] = metrics(branches[0][a], branches[1][a], y, w)[0][
                "common_rule"
            ]
        rows.append(r)
    stats = {}
    for task in ("HSR", "EOR"):
        for field in ("coverage", "accuracy"):
            sub = [r for r in rows if r["task"] == task and r[field]]
            totals = {
                a: sum(r[field][a] for r in sub) * (2 if field == "coverage" else 1)
                for a in vals
            }
            tests = {
                a: paired(
                    [r["stem"] for r in sub],
                    [
                        r[field]["outgoing"]
                        - (
                            r[field][a]
                            if a != "fixed"
                            else sum(r[field][f"p{i}"] for i in range(4)) / 4
                        )
                        for r in sub
                    ],
                )
                for a in ["fixed", "incoming"]
            }
            stats[task + "_" + field] = dict(n=len(sub), totals=totals, tests=tests)
            print(
                task,
                field,
                totals,
                [(t["mean"], t["ci95"], t["sign_p"]) for t in tests.values()],
            )
    write(root / "pre.json", dict(at=reader.now(), design=HASH, stats=stats, rows=rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
