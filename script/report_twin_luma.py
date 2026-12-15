"""Audit sealed stores and compute interval coverage from headers alone."""

from pathlib import Path
import sys, time
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma import (
    origin,
    read,
    reader,
    write,
    MODES,
    DESIGN,
    unpack,
    SIZE,
)
from script.run_twin_edge import metadata
from script_core.twin_edge import HEAD, INFO, start
from script.report_twin_ledger import normalized, paired
from script.audit_lv_answers import verify

PAIRS = [("CC", "CL"), ("LC", "LL"), ("CC", "LL"), ("CC", "LC"), ("CL", "LL")]


def select(path, a):
    assert path.stat().st_size == SIZE
    with path.open("rb") as f:
        m, closed, n, g, admit, copies, prior = HEAD.unpack(f.read(HEAD.size))
        assert closed and m[0] == 65 + MODES.index(a) and g >= 8 and not any(prior)
        headers = []
        for i in range(8):
            f.seek(start(i))
            headers.append(unpack(INFO.unpack(f.read(INFO.size))))
    picks = sorted(
        sorted(range(8), key=lambda j: (-headers[j][2], headers[j][0]))[:2],
        key=lambda j: headers[j][0],
    )
    return headers, picks


def summarize(rows, n):
    keys = [r["stem"] for r in rows]
    y = {a: np.array([sum(r["hit"][str(n)][a]) for r in rows]) for a in MODES}
    tests = {}
    for a, b in PAIRS:
        diff = y[a] - y[b]
        t = paired(keys, diff / 2)
        verify(
            keys,
            diff,
            2,
            dict(
                net=float(diff.sum() / 2), ci=100 * np.array(t["ci95"]), p=t["sign_p"]
            ),
        )
        tests[a + "-" + b] = t
    return dict(
        n=len(rows) * 2, totals={a: int(x.sum()) for a, x in y.items()}, tests=tests
    )


def run(root):
    _, src = origin(root)
    seal = read(root / "sealed.json")
    assert seal["design"] == DESIGN and seal["sha"] == reader.sha(root / "records.json")
    records = read(root / "records.json")
    rows = []
    elapsed = 0
    for uid, q in metadata(src).items():
        r = dict(uid=uid, stem=normalized(q), task=q["task"], times=[], ids=[])
        if q["evidence_intervals"]:
            r["hit"] = {str(n): {a: [] for a in MODES} for n in (2, 8)}
        for b in "AB":
            k = uid + "_" + b
            times, ids, blocks = {}, {}, {}
            for a in MODES:
                rec = records[k]["arms"][a]
                path = root / "states" / (k + "_" + a)
                assert reader.sha(path) == rec["sha"]
                t = time.process_time()
                headers, picks = select(path, a)
                elapsed += time.process_time() - t
                assert [list(h) for h in sorted(headers)] == rec["entries"]
                times[a] = [headers[j][1] for j in picks]
                ids[a] = [headers[j][0] for j in picks]
                assert times[a][0] < times[a][1] < q["t_query"]
                blocks[a] = sorted((h[0] // 4, h[2]) for h in headers)
                if "hit" in r:
                    for n, seq in [(2, times[a]), (8, [h[1] for h in headers])]:
                        r["hit"][str(n)][a].append(
                            int(
                                all(
                                    any(lo <= t <= hi for t in seq)
                                    for lo, hi in q["evidence_intervals"][b]
                                )
                            )
                        )
            for a, z in PAIRS[:2]:
                assert blocks[a] == blocks[z]
                assert [v // 4 for v in ids[a]] == [v // 4 for v in ids[z]]
            r["times"].append(times)
            r["ids"].append(ids)
        rows.append(r)
    stats = {}
    for task in ["HSR", "EOR"]:
        group = [r for r in rows if r["task"] == task]
        stats[task] = {
            str(n): summarize([r for r in group if "hit" in r], n) for n in [2, 8]
        }
        stats[task]["overlap"] = {
            a
            + "-"
            + z: dict(
                Counter(len(set(b[a]) & set(b[z])) for r in group for b in r["ids"])
            )
            for a, z in PAIRS
        }
        for n in ["2", "8"]:
            s = stats[task][n]
            print(
                task, n, s["totals"], [(a, t["sign_p"]) for a, t in s["tests"].items()]
            )
    assert (
        len(rows) == 142
        and stats["HSR"]["2"]["totals"]["CC"] == 86
        and stats["EOR"]["2"]["totals"]["CC"] == 30
    )
    passed = all(
        t["ci95"][0] > 0 and t["sign_p"] < 0.05
        for k, t in stats["HSR"]["2"]["tests"].items()
        if k in ["CC-CL", "LC-LL"]
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            passed=passed,
            seal=reader.sha(root / "sealed.json"),
            stats=stats,
            rows=rows,
            read_cpu=elapsed,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
