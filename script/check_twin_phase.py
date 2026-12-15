"""Posthoc phase sensitivity and independent count verification, labels only for evaluation."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_ledger import read, write, reader, Ledger, paired


def run(root):
    report = read(root / "intervals.json")
    d = root / "gpu/shards/s0"
    hashes = read(d / "hashes.json")
    stats = {}
    for task in ["HSR", "EOR"]:
        stems = []
        results = []
        misses = []
        for r in report["rows"]:
            if r["task"] != task:
                continue
            stems.append(r["stem"])
            pair = []
            for branch, b in zip("AB", r["branches"], strict=True):
                k = r["uid"] + "_" + branch
                f = d / (k + ".bin")
                assert reader.sha(f) == hashes[k]
                s = Ledger(f.read_bytes())
                times = np.array([s.at(i)[1] for i in range(s.n)])
                bounds = np.array(b["intervals"])
                lo = times.searchsorted(bounds[:, 0])
                hi = times.searchsorted(bounds[:, 1], side="right")
                spans = [set(range(i, j)) for i, j in zip(lo, hi)]
                misses.extend(float(z - a) for (a, z), x in zip(bounds, spans) if not x)
                assert sorted(set.union(*spans)) == b["ids"]
                n = s.n // 4 * 4
                raw = [s.at(i) for i in range(n)]
                labels = [x[3] for x in raw]
                bits = [int.from_bytes(x[4], "big") for x in raw]
                act = np.r_[False, np.diff(labels) != 0].reshape(-1, 4)
                delta = np.array(
                    [0] + [(a ^ z).bit_count() for a, z in zip(bits, bits[1:])]
                ).reshape(-1, 4)
                start = np.arange(0, n, 4)
                ids = {f"p{i}": start + i for i in range(4)}
                ids.update(action=start + act.argmax(1), novel=start + delta.argmax(1))
                scores = {}
                for a, v in ids.items():
                    hits = sum(bool(x.intersection(v.tolist())) for x in spans)
                    scores[a] = int(hits == len(spans))
                    if a in b["coverage"]:
                        ref = b["coverage"][a]
                        assert (hits, scores[a], len(v)) == (
                            ref["hits"],
                            ref["all"],
                            ref["reads"],
                        )
                pair.append(scores)
            results.append({a: (pair[0][a] + pair[1][a]) / 2 for a in scores})
        total = {a: int(sum(r[a] * 2 for r in results)) for a in scores}
        tests = {
            a: paired(
                stems,
                [r[a] - sum(r["p" + str(i)] for i in range(4)) / 4 for r in results],
            )
            for a in ("novel", "action")
        }
        stats[task] = dict(total=total, tests=tests, misses=misses)
        print(
            task,
            total,
            len(misses),
            max(misses),
            [(a, t["mean"], t["ci95"], t["sign_p"]) for a, t in tests.items()],
        )
    write(root / "phase.json", dict(at=reader.now(), stats=stats))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
