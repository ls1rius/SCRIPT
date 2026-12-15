"""Offline control for rank preferences in the two-phase coverage result."""

from pathlib import Path
import itertools, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_repeat import data, sources, reader, read, write, DESIGN
from script_core.twin_edge import start, INFO

ranks = list(itertools.combinations(range(8), 2))


def summarize(rows):
    n = len(rows)
    keys = np.array([r["stem"] for r in rows])
    valid = keys[:, None] != keys[None, :]
    hit = np.array([r["hit"] for r in rows], int)
    pattern = np.array([r["pattern"] for r in rows])
    assert hit.shape == (n, 4, 28)
    all_fixed = hit.min(1)
    fixed = all_fixed.sum(0)
    cv = (valid @ all_fixed).argmax(1)
    # rows are recipients, columns are donor pairs, preserving phase/branch structure.
    swap = np.stack([hit[:, j, pattern[:, j]] for j in range(4)]).min(0)
    own = np.diag(swap)
    assert np.array_equal(own, [r["Pfull"] for r in rows])
    assert np.array_equal(all_fixed[:, ranks.index((1, 5))], [r["Ufull"] for r in rows])
    borrowed = (valid * swap).sum(1) / valid.sum(1)
    train = all_fixed[np.arange(n), cv]
    k, inv = np.unique(keys, return_inverse=True)
    draws = np.random.default_rng(1213).integers(len(k), size=(10000, len(k)))
    denom = np.bincount(inv)[draws].sum(1)

    def compare(x):
        num = np.bincount(inv, weights=own - x)[draws].sum(1)
        return dict(
            total=float(x.sum()),
            ci=np.percentile(100 * num / denom, [2.5, 97.5]).tolist(),
        )

    return dict(
        n=n,
        stems=len(k),
        change=int(own.sum()),
        best=int(fixed.max()),
        positions=[ranks[i] for i in np.flatnonzero(fixed == fixed.max())],
        fixed=fixed.tolist(),
        loo=compare(train),
        other=compare(borrowed),
        cv=cv.tolist(),
        borrowed=borrowed.tolist(),
    )


def run(root):
    assert (
        reader.sha(root / "ranks-design.json")
        == "9a8cdef150eeb8aabb16fe7ea6ca21abd097bf9d0dc04073a1ebca8a5ff26120"
    )
    cfg = read(root / "ranks-design.json")
    assert cfg["parent"] == DESIGN and reader.sha(root / "inputs.json") == cfg["inputs"]
    phase, _, meta = data(root)
    src, _ = sources(phase)
    hashes = read(src / "records.json")
    rows = []
    for r in read(root / "inputs.json")["rows"]:
        if not r["coverage"]:
            continue
        uid = r["uid"]
        q = meta[uid]
        hits = []
        pattern = []
        for b in "AB":
            key = uid + "_" + b
            for j in (0, 1):
                path = src / "states" / f"{key}_{j}P.bin"
                assert reader.sha(path) == hashes[key]["phases"][j]["sha"]["P"]
                headers = []
                with path.open("rb") as f:
                    for t in range(8):
                        f.seek(start(t))
                        headers.append(INFO.unpack(f.read(INFO.size)))
                headers.sort()
                chosen = tuple(
                    sorted(sorted(range(8), key=lambda i: -headers[i][2])[:2])
                )
                pattern.append(ranks.index(chosen))
                hits.append(
                    [
                        int(
                            all(
                                any(lo <= headers[i][1] <= hi for i in pair)
                                for lo, hi in q["evidence_intervals"][b]
                            )
                        )
                        for pair in ranks
                    ]
                )
                assert hits[-1][pattern[-1]] == r["coverage"][b + "PQ"[j]]
        rows.append(dict(r, hit=hits, pattern=pattern))
    results = {
        a: summarize([r for r in rows if r["task"] == a]) for a in ("HSR", "EOR")
    }
    for a, d in results.items():
        print(a, {k: v for k, v in d.items() if k not in ("borrowed", "cv", "fixed")})
    write(
        root / "ranks.json",
        dict(
            design=reader.sha(root / "ranks-design.json"),
            ranks=ranks,
            stats=results,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
