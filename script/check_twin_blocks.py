"""Paired, equal-count selections from chronological TwinPast sign codes."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.report_twin_ledger import (
    Ledger,
    metadata,
    score,
    reader,
    read,
    write,
    paired,
    metrics,
    normalized,
)


def stream(records):
    prev = None
    block = []
    for i, (_, _, _, label, code) in enumerate(records):
        key = int.from_bytes(code, "little")
        delta = (prev[0] ^ key).bit_count() if prev else 0
        changed = bool(prev and prev[1] != label)
        block.append((i, changed, delta, code))
        prev = key, label
        if len(block) == 4:
            choices = {f"p{j}": x for j, x in enumerate(block)}
            choices["action"] = max(block, key=lambda x: x[1])
            choices["novel"] = max(block, key=lambda x: x[2])
            yield choices
            block = []


def main(root):
    assert (
        reader.sha(root / "block_design.txt")
        == "1fa6dc60ef68335815453efa388fc8ef969a4d6ee941b827a279a2a92bb69c99"
    )
    old = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    src = root / "gpu/shards/s0"
    hashes = read(src / "hashes.json")
    with np.load(root / "text.npz") as z:
        features = dict(zip(z["phrases"].tolist(), z["features"], strict=True))
    checks = 0
    rows = []
    for uid, q in metadata(root).items():
        results = []
        for bi, b in enumerate("AB"):
            k = uid + "_" + b
            p = src / (k + ".bin")
            assert reader.sha(p) == hashes[k]
            state = Ledger(p.read_bytes())
            blocks = list(stream(state.at(i) for i in range(state.n)))
            half = (state.n + 1) // 2
            used = blocks[: half // 4]
            assert used and len(blocks) == state.n // 4
            scores = {}
            for arm in used[0]:
                ids = [u[arm][0] for u in used]
                assert [i // 4 for i in ids] == list(range(len(used)))
                raw = b"".join(u[arm][3] for u in used)
                x = (
                    np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
                    .reshape(-1, 768)
                    .astype(float)
                    * 2
                    - 1
                )
                s = score(q, features, x)
                if arm == "p0" and not half % 4:
                    np.testing.assert_allclose(
                        s, old[uid]["fourth"]["raw"][bi], atol=1e-12, rtol=0
                    )
                    checks += 1
                scores[arm] = dict(ids=ids, scores=s)
            results.append(scores)
        y, z = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        row = dict(uid=uid, task=q["task"], stem=normalized(q), branches=results)
        for arm in scores:
            row[arm] = metrics(*(s[arm]["scores"] for s in results), y, z)[0][
                "common_rule"
            ]
        rows.append(row)
    stats = {}
    for task in ("EOR", "HSR"):
        t = [r for r in rows if r["task"] == task]
        stats[task] = dict(
            reads=sum(len(b["p0"]["ids"]) for r in t for b in r["branches"]),
            different={
                a: sum(
                    i != j
                    for r in t
                    for b in r["branches"]
                    for i, j in zip(b[a]["ids"], b["p0"]["ids"], strict=True)
                )
                for a in ("action", "novel")
            },
            totals={a: sum(r[a] for r in t) for a in scores},
            tests={
                a: paired([r["stem"] for r in t], [r[a] - r["p0"] for r in t])
                for a in ("action", "novel")
            },
        )
        print(task, stats[task])
    assert checks and len(rows) == 142
    write(
        root / "blocks.json",
        dict(at=reader.now(), checks=checks, stats=stats, rows=rows),
    )
    print("checks", checks)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
