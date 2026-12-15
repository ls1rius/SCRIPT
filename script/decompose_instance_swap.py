"""Cross temporal choice with template identity, comparing the same saved peaks."""

from pathlib import Path
import sys, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_instance_swap import inputs, read, write, reader, matches, inside
from script.report_mid_ties import exact_flip


def main(root):
    _, cases = inputs(root)
    data = read(root / "retrieval.json")
    pairs = read(root / "pairs.json")["pairs"]
    assert [u for pair in pairs for u in pair] == [r["uid"] for r in data["rows"]]
    scores = []
    for row in data["rows"]:
        result = {}
        for a, b in itertools.product(range(2), repeat=2):
            j = row["choices"][a]["fusion"]
            pt = row["choices"][b]["points"][j]
            boxes = matches(cases[row["uid"]], row["indices"][j])
            result["OS"[a] + "OS"[b]] = int(any(inside(pt, box) for box in boxes))
            if a == b:
                old = row[["own", "swap"][a]]
                assert (
                    old["fusion_time"] == int(bool(boxes))
                    and old["fusion"] == result["OS"[a] + "OS"[b]]
                )
        scores.append(result)
    x = {k: np.array([r[k] for r in scores]) for k in scores[0]}
    stats = {}
    for name, diff, scale in [
        ("joint", x["OO"] - x["SS"], 1),
        ("time", x["OO"] + x["OS"] - x["SO"] - x["SS"], 2),
        ("space", x["OO"] + x["SO"] - x["OS"] - x["SS"], 2),
    ]:
        delta = diff.reshape(-1, 2).sum(1)
        stats[name] = dict(net=int(delta.sum()) / scale, p=exact_flip(delta.tolist()))
    assert stats["joint"]["p"] == data["stats"]["fusion"]["p"]
    totals = {k: int(v.sum()) for k, v in x.items()}
    print(totals, stats)
    write(
        root / "crossed.json",
        dict(
            retrieval=reader.sha(root / "retrieval.json"),
            totals=totals,
            stats=stats,
            scores=scores,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
