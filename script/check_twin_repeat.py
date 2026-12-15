"""Cross-check all stored priority bitsets from raw scores and strict maxima."""

from pathlib import Path
import sys, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_repeat import data, read, write, reader, contrast


def run(root):
    phase, focus, meta = data(root)
    report = read(root / "report.json")
    assert report["phase_sha"] == reader.sha(phase / "report.json")
    rows = []
    for r in report["rows"]:
        q = meta[r["uid"]]
        table = {}
        strict = {}
        n = len(q["options"])
        for exp, arms in [(phase, "PUQV"), (focus, "FT")]:
            for branch in "AB":
                uid = r["uid"] + "_" + branch
                gold = "ABCDEF".index(q["answer_" + branch.lower()])
                scores = read(exp / "7b/shards/s0" / (uid + ".json"))
                for a, k in zip(arms, "PUQV"):
                    raw = scores[k]["raw"]
                    top = {i for i, v in enumerate(raw) if v == max(raw)}
                    table.setdefault(a, []).append((top, gold))
                    strict[a] = int(strict.get(a, 1) and top == {gold})
        per = {
            a: np.unpackbits(np.frombuffer(bytes.fromhex(buf), dtype=np.uint8))
            for a, buf in r["scores"].items()
        }
        for a, t in table.items():
            values = [
                all(next(i for i in p if i in top) == gold for top, gold in t)
                for p in itertools.permutations(range(n))
            ]
            assert abs(np.mean(values) - per[a].mean()) < 1e-10
            assert strict[a] == int(per[a].all())
        for a in ("PQ", "UV", "PQF", "UVT"):
            checks = [pair for k in a for pair in table[k]]
            y = [
                all(next(i for i in p if i in top) == gold for top, gold in checks)
                for p in itertools.permutations(range(n))
            ]
            assert abs(np.mean(y) - np.prod([per[k] for k in a], axis=0).mean()) < 1e-10
            strict[a] = int(all(strict[k] for k in a))
        rows.append(dict(task=r["task"], stem=r["stem"], n=n, strict=strict))
    out = {}
    for t in ("HSR", "EOR"):
        part = [r for r in rows if r["task"] == t]
        totals = {a: sum(r["strict"][a] for r in part) for a in part[0]["strict"]}
        diff = np.array([r["strict"]["PQ"] - r["strict"]["UV"] for r in part])
        test = contrast(
            [r["stem"] for r in part], np.repeat(diff[:, None], 720, axis=1)
        )
        by_n = {
            n: dict(
                n=sum(r["n"] == n for r in part),
                net=sum(int(d) for r, d in zip(part, diff) if r["n"] == n),
            )
            for n in sorted(set(r["n"] for r in part))
        }
        out[t] = dict(totals=totals, strict=test, options=by_n)
        print(t, totals, test["sign_p"], by_n)
    write(root / "strict.json", dict(sha=reader.sha(root / "report.json"), results=out))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
