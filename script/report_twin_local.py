"""Recompute all choices from a separate sealed journal using rational arithmetic."""

from pathlib import Path
from collections import Counter
from fractions import Fraction
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_local import read, write, reader, Local, DESIGN, MODES, SIZE, Y
from script.check_twin_peak_gap import Luma, normalized, test, stab
from script.check_twin_peak_admission import available


def schedules(scores):
    blocks = [
        max(range(i, min(len(scores), i + 4)), key=scores.__getitem__)
        for i in range(0, len(scores), 4)
    ]
    normalized = []
    for j, i in enumerate(blocks):
        prev = [scores[t] for t in blocks[max(0, j - 4) : j]]
        baseline = Fraction(sum(prev), max(1, len(prev)))
        normalized.append(Fraction(scores[i]) / (4 * Y + baseline))
    g = []
    l = []
    for start in range(0, len(blocks), 4):
        g.append(max(blocks[start : start + 4], key=scores.__getitem__))
        l.append(
            blocks[
                max(
                    range(start, min(start + 4, len(blocks))),
                    key=normalized.__getitem__,
                )
            ]
        )
    return dict(G=g, L=l, F=blocks[::4])


def flags(iv, times, trace, top):
    def hits(p):
        w = stab(iv, [times[i] for i in p])
        return int(bool(w) and len(w) <= 2)

    mask = [sum(1 << j for j, (l, h) in enumerate(iv) if l <= t <= h) for t in times]
    full = 2 ** len(iv) - 1
    result = {}
    for name, x in (("ever", trace), ("final", top)):
        result[name] = hits([i + r for i in x for r in (0, 1)])
        assert result[name] == available(x, mask, full)
    result["PL"] = hits(top[:2])
    assert result["PL"] == int(mask[top[0]] | mask[top[1]] == full)
    assert result["PL"] <= result["final"] <= result["ever"]
    return result


def run(d):
    assert reader.sha(d / "design.json") == DESIGN
    cfg = read(d / "design.json")
    for f, v in cfg["hashes"].items():
        assert reader.sha(ROOT / f) == v
    root = ROOT / cfg["source"]
    old = read(root / "sealed.json")["results"]
    audit = read(root / "audit.json")
    cases = read(root / "7b/cases.json")
    s = ROOT / cfg["luma"]
    prior = read(s / "records.json")
    records = read(d / "sealed.json")["results"]
    assert records.keys() == old.keys() == audit.keys()
    branches = {}
    counts = Counter()
    for k, r in records.items():
        path = s / "states" / (k + "_four")
        assert reader.sha(path) == prior[k]["arms"]["four"]["sha"]
        obj = Luma.restore(path.read_bytes())
        n = r["n"]
        assert n == obj.header[5] == old[k]["n"]
        log = [obj.at(i) for i in range(n)]
        ts = [x[0] for x in log]
        score = [x[1] for x in log[1:]]
        seq = schedules(score)
        rank = lambda i: (-score[i], i)
        blocks = [
            max(range(i, min(i + 4, len(score))), key=score.__getitem__)
            for i in range(0, len(score), 4)
        ]
        seq["K"] = [
            t
            for j, t in enumerate(blocks)
            if t in sorted(blocks[: j + 1], key=rank)[:3]
        ]
        counts.update(
            dict(
                resumes=r["resumes"],
                n=n,
                changed_epochs=sum(
                    x != y for x, y in zip(seq["G"], seq["L"], strict=True)
                ),
            )
        )
        branches[k] = {}
        for a, trace in seq.items():
            if a == "K":
                top = sorted(trace, key=rank)[:3]
                assert top == old[k]["peaks"] and len(trace) == old[k]["writes"]
            else:
                rec = r["arms"][a]
                assert rec["commits"] == trace
                pool = []
                for t in trace:
                    if len(pool) == 3:
                        pool.remove(max(pool, key=rank))
                    pool.append(t)
                top = sorted(pool, key=rank)
                p = d / "states" / (k + "_" + a)
                assert p.stat().st_size == SIZE and reader.sha(p) == rec["sha"]
                x = Local.restore(p.read_bytes())
                assert x.header[:6] == (
                    a.encode(),
                    True,
                    n,
                    len(trace),
                    len(trace),
                    rec["copies"],
                )
                assert (
                    top
                    == rec["top"]
                    == sorted(
                        [x.info(j)[0] for j in range(0, 2 * len(top), 2)], key=rank
                    )
                )
                assert sorted(top[:2]) == [m[0] for m, _ in x.read("PL")]
                if rec["cpu"] is not None:
                    counts[a + "_cpu"] += rec["cpu"]
                    counts[a + "_timed_n"] += n
                counts[a + "_copies"] += rec["copies"]
            counts[a + "_writes"] += len(trace)
            if not audit[k]["intervals"]:
                continue
            branches[k][a] = {
                ms: flags(
                    [(l - ms / 1000, h + ms / 1000) for l, h in audit[k]["intervals"]],
                    ts,
                    trace,
                    top,
                )
                for ms in (0, 125)
            }
    print(counts)
    results = {}
    for task in ("HSR", "EOR"):
        for ms in (0, 125):
            rows = []
            for k, data in branches.items():
                if not k.endswith("_A") or not data or audit[k]["task"] != task:
                    continue
                row = dict(uid=k[:-2], stem=normalized(cases[k]))
                for a in data:
                    for m in ("ever", "final", "PL"):
                        row[a + m] = int(
                            all(branches[k[:-1] + b][a][ms][m] for b in "AB")
                        )
                rows.append(row)
            totals = {
                a: sum(r[a] for r in rows) for a in rows[0] if a not in ("uid", "stem")
            }
            assert len(rows) == (68 if task == "HSR" else 55)
            stat = test(
                [r["stem"] for r in rows], [r["Lever"] - r["Gever"] for r in rows]
            )
            print(task, ms, totals, stat["gain"], stat["loss"], stat["p"], stat["ci"])
            results[task + str(ms)] = dict(rows=rows, totals=totals, stat=stat)
    write(
        d / "report.json",
        dict(
            counts=counts,
            results=results,
            branches=branches,
            seal=reader.sha(d / "sealed.json"),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
