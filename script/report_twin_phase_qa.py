"""Verify focus inputs against the sealed stores. Evaluate paired 2-image outcomes."""

import sys, hashlib, itertools
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_phase_qa import ARMS, Phase, reader, read, write, sources, DESIGN
from script.report_twin_ledger import normalized, paired, metrics


def compare(rows, field):
    return dict(
        n=len(rows),
        totals={a: sum(r[field][a] for r in rows) for a in ARMS},
        tests={
            a: paired(
                [r["stem"] for r in rows], [r[field][b] - r[field][a] for r in rows]
            )
            for b, a in ("PU", "QV")
        },
    )


def audit(root):
    src, meta = sources(root)
    d = root / "7b"
    reader.clean.verify(d)
    cases = read(d / "cases.json")
    cv2.setNumThreads(1)
    rows = []
    for uid, q in meta.items():
        r = dict(uid=uid, stem=normalized(q), task=q["task"], choices=[])
        if q["evidence_intervals"]:
            r["coverage"] = dict.fromkeys(ARMS, 0)
        for b in "AB":
            k = uid + "_" + b
            case = cases[k]
            assert (
                case["options"] == q["options"]
                and case["question"] == q["question"]
                and case["untimed"] == ARMS
            )
            x = np.load(d / "frames" / (k + ".npy"))
            stores = {}
            arms = {}
            for phase, pair in enumerate(("PU", "QV")):
                path = src / "states" / f"{k}_{phase}P.bin"
                data = Phase.restore(path.read_bytes()).read()
                p = sorted(
                    np.argsort([-v[0][2] for v in data], kind="stable")[:2].tolist()
                )
                for arm, indices in zip(pair, (p, [1, 5])):
                    stores[arm] = data
                    arms[arm] = indices
            for a, seq in arms.items():
                ts = []
                assert sorted(case["arms"][a]) == case["clock"][a]
                for j, i in zip(seq, case["arms"][a], strict=True):
                    (n, t, _, _), buf = stores[a][j]
                    assert (
                        2 * n + int(a in "QV") == case["ordinals"][i]
                        and t == case["times"][i]
                        and t < q["t_query"]
                    )
                    assert np.array_equal(
                        x[i],
                        cv2.cvtColor(
                            np.frombuffer(buf, np.uint8).reshape(294, 336),
                            cv2.COLOR_YUV2RGB_I420,
                        ),
                    )
                    ts.append(t)
                if "coverage" in r:
                    r["coverage"][a] += (
                        int(
                            all(
                                any(lo <= t <= hi for t in ts)
                                for lo, hi in q["evidence_intervals"][b]
                            )
                        )
                        / 2
                    )
            r["choices"].append(arms)
        rows.append(r)
    assert len(rows) == 142 and len(cases) == 284
    stats = {
        t: compare([r for r in rows if r["task"] == t and "coverage" in r], "coverage")
        for t in ["EOR", "HSR"]
    }
    write(
        root / "audit.json",
        dict(at=reader.now(), stats=stats, rows=rows, design=DESIGN),
    )
    print({t: v["totals"] for t, v in stats.items()})


def report(root):
    _, meta = sources(root)
    d = root / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    folder = d / "shards/s0"
    assert read(folder / "progress.json")["completed"] == 284
    rows = read(root / "audit.json")["rows"]
    seconds = 0.0
    for r in rows:
        k = r["uid"]
        q = meta[k]
        scores = [read(folder / (k + "_" + b + ".json")) for b in "AB"]
        for s in scores:
            assert list(s) == ARMS and len({v["tokens"] for v in s.values()}) == 1
            assert all(
                len(v["raw"]) == len(q["options"]) and v["image_tokens"] == 168
                for v in s.values()
            )
            seconds += sum(v["seconds"] or 0 for v in s.values())
        y, w = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        r.update(correct={}, individual={}, ties={})
        for a in ARMS:
            x, z = [s[a]["raw"] for s in scores]
            m, _ = metrics(x, z, y, w)
            r["correct"][a] = m["common_rule"]
            assert np.isfinite(x + z).all()
            left = {i for i, v in enumerate(x) if v == max(x)}
            right = {i for i, v in enumerate(z) if v == max(z)}
            direct = (
                sum(
                    next(i for i in order if i in left) == y
                    and next(i for i in order if i in right) == w
                    for order in itertools.permutations(range(6))
                )
                / 720
            )
            assert abs(direct - r["correct"][a]) < 1e-12
            r["individual"][a] = (
                sum(int(s[i] == max(s)) / s.count(max(s)) for i, s in [(y, x), (w, z)])
                / 2
            )
            r["ties"][a] = m["tie"]
    stats = {
        t: {
            f: compare([r for r in rows if r["task"] == t], f)
            for f in ("correct", "individual", "ties")
        }
        for t in ["HSR", "EOR"]
    }
    tests = stats["HSR"]["correct"]["tests"]
    passed = all(
        tests[a]["sign_p"] < 0.05 and tests[a]["ci95"][0] > 0 for a in ("U", "V")
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            stats=stats,
            rows=rows,
            seconds=seconds,
        ),
    )
    print(passed, stats)


if __name__ == "__main__":
    {"audit": audit, "report": report}[sys.argv[1]](Path(sys.argv[2]).resolve())
