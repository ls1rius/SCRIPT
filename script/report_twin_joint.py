"""Audit closed-state replay and evaluate question-time fusion at fixed image input."""

from pathlib import Path
import sys, time
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_joint import (
    source,
    pixels,
    read,
    reader,
    write,
    metadata,
    Ledger,
    DESIGN,
)
from script.report_twin_ledger import examine, score, split, paired, metrics, normalized
from script.check_twin_blocks import stream


def z(x):
    a = np.array(x, float)
    if a.ndim != 1 or a.size < 2 or not np.isfinite(a).all():
        raise ValueError("invalid scores")
    if a.min() == a.max():
        return np.zeros_like(a)
    return (a - a.mean()) / a.std()


def fuse(v, side):
    base = z(v)
    return dict(V=v, **{a: (base + z(s)).tolist() for a, s in side.items()})


def replay(root):
    src = source(root)
    d = root / "7b"
    reader.clean.verify(d)
    cases = read(d / "cases.json")
    folder = src / "gpu/shards/s0"
    hashes = read(folder / "hashes.json")
    old = {r["uid"]: r for r in read(src / "report.json")["rows"]}
    blocks = {r["uid"]: r for r in read(src / "blocks.json")["rows"]}
    with np.load(src / "text.npz") as data:
        vec = dict(zip(data["phrases"].tolist(), data["features"], strict=True))
    cv2.setNumThreads(1)
    result = {}
    elapsed = []
    for uid, q in metadata(src).items():
        for j, b in enumerate("AB"):
            k = uid + "_" + b
            p = folder / (k + ".bin")
            assert reader.sha(p) == hashes[k]
            state = Ledger(p.read_bytes())
            c = cases[k]
            assert c["question"] == q["question"] and c["options"] == q["options"]
            assert c["arms"] == {"V": list(range(8))} and c["untimed"] == ["V"]
            assert list(zip(c["ordinals"], c["times"], strict=True)) == state.slots()
            assert np.array_equal(pixels(state), np.load(d / "frames" / (k + ".npy")))
            arms = examine(state)
            t = time.perf_counter()
            full = score(q, vec, arms["full"])
            elapsed.append(time.perf_counter() - t)
            result[k] = {}
            for a in ("full", "reverse", "fourth", "live"):
                s = full if a == "full" else score(q, vec, arms[a])
                assert s == old[uid][a]["raw"][j]
                result[k][a] = s
            chosen = list(stream(state.at(i) for i in range(len(arms["full"]))))
            for a in ("p0", "action", "novel"):
                ids = [item[a][0] for item in chosen]
                ref = blocks[uid]["branches"][j][a]
                assert ids == ref["ids"]
                s = score(q, vec, arms["full"][ids])
                assert s == ref["scores"]
                result[k][a] = s
    assert len(result) == 284 and set(result) == set(cases)
    return result, sum(elapsed)


def summarize(rows):
    stems = [r["stem"] for r in rows]
    totals = {
        a: {
            f: sum(r["results"][a][f] for r in rows)
            for f in ("common_rule", "branch", "tie")
        }
        for a in rows[0]["results"]
    }
    tests = {
        a: paired(
            stems,
            [
                r["results"]["full"]["common_rule"] - r["results"][a]["common_rule"]
                for r in rows
            ],
        )
        for a in totals
        if a != "full"
    }
    return dict(pairs=len(rows), totals=totals, tests=tests)


def report(root):
    src = source(root)
    d = root / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    out = d / "shards/s0"
    side, elapsed = replay(root)
    assert read(out / "progress.json")["completed"] == len(side)
    assert {p.stem for p in out.glob("twinpast_*.json")} == set(side)
    rows = []
    seconds = []
    for uid, q in metadata(src).items():
        pred = []
        for b in "AB":
            k = uid + "_" + b
            obj = read(out / (k + ".json"))
            assert list(obj) == ["V"]
            v = obj["V"]
            assert v["image_tokens"] == 672 and len(v["raw"]) == len(q["options"])
            seconds.append(v["seconds"])
            pred.append(fuse(v["raw"], side[k]))
        y, w = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        r = dict(
            uid=uid,
            task=q["task"],
            stem=normalized(q),
            compound=max(map(len, split(q))) > 1,
            results={},
        )
        for a in pred[0]:
            s, t = [x[a] for x in pred]
            m, _ = metrics(s, t, y, w)
            m["branch"] = sum(
                int(v[g] == max(v)) / v.count(max(v)) for v, g in [(s, y), (t, w)]
            )
            r["results"][a] = dict(m, raw=[s, t])
        rows.append(r)
    stats = {
        task: summarize([r for r in rows if r["task"] == task])
        for task in ("EOR", "HSR")
    }
    tests = stats["EOR"]["tests"]
    passed = all(
        tests[a]["ci95"][0] > 0 and tests[a]["sign_p"] < 0.05 for a in ("V", "reverse")
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            design=DESIGN,
            complete=True,
            passed=passed,
            stats=stats,
            forward_seconds=sum(seconds),
            alignment_seconds=elapsed,
            rows=rows,
        ),
    )
    print(passed, stats)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["audit"]:
        scores, elapsed = replay(root)
        print(len(scores), elapsed)
    else:
        report(root)
