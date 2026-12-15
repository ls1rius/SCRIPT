"""Re-evaluate all pair priorities using the actual option count."""

from pathlib import Path
import sys, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write_qa import reader, read, write, inputs, ARMS


def run(root):
    d = root / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    _, _, _, _, meta = inputs(root)
    jobs = read(d / "cases.json")
    report = read(root / "report.json")
    refs = {r["uid"]: r for r in report["rows"]}
    groups = {}
    for u, q in meta.items():
        intervals = q["evidence_intervals"]
        g = groups.setdefault(q["task"], {a: {} for a in ("DL", "FL", "DU", "FU")})
        scores = {}
        covered = {}
        for a in ARMS:
            branches = []
            hits = []
            for b in "AB":
                k = u + "_" + b
                c = jobs[k]
                out = read(d / "shards/s0" / (k + ".json"))[a]
                gold = ord(q["answer_" + b.lower()]) - 65
                logits = out["raw"]
                branches.append(
                    [
                        int(max(p, key=lambda j: logits[j]) == gold)
                        for p in itertools.permutations(range(len(logits)))
                    ]
                )
                if intervals:
                    times = [c["times"][j] for j in c["arms"][a]]
                    hits.append(
                        all(
                            any(lo <= t <= hi for t in times) for lo, hi in intervals[b]
                        )
                    )
            x, y = np.array(branches)
            scores[a] = float((x * y).mean())
            covered[a] = sum(hits)
            assert abs(scores[a] - refs[u]["pair"][a]) < 1e-10
            assert abs((x + y).mean() - refs[u]["single"][a]) < 1e-10
        for a in g:
            anchor = "P" + a[1]
            tag = (
                "missing"
                if not intervals
                else (
                    "more"
                    if covered[anchor] > covered[a]
                    else "less" if covered[anchor] < covered[a] else "equal"
                )
            )
            cell = g[a].setdefault(tag, dict(n=0, net=0.0))
            cell["n"] += 1
            cell["net"] += scores[anchor] - scores[a]
    print(groups)
    write(
        root / "checked.json", dict(sha=reader.sha(root / "report.json"), groups=groups)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
