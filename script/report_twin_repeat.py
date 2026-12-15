"""Replicate both-branch correctness across separately observed sampling phases."""

import sys, itertools, math
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_phase_qa import sources, reader, read, write
from script.report_twin_ledger import normalized
from script.report_twin_orientation import test
from script.audit_lv_answers import verify

DESIGN = "f096504d422821d4ee30a22b34c6ed07435560d8462a57e70d6738ff3bd7f7db"
priority = np.argsort(np.array(list(itertools.permutations(range(6)))), axis=1)


def credit(raw, gold):
    assert 0 <= gold < len(raw) <= 6 and np.all(np.isfinite(raw))
    top = np.flatnonzero(np.asarray(raw) == max(raw))
    return (top[priority[:, top].argmin(1)] == gold).astype(int)


def contrast(keys, diff):
    t = test(keys, diff)
    nums = diff.sum(1)
    g = math.gcd(720, *nums.tolist())
    verify(
        keys,
        nums // g,
        720 // g,
        dict(p=t["sign_p"], net=t["net"], ci=np.array(t["ci95"]) * 100),
    )
    return t


def data(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    phase, focus = [ROOT / cfg[a] for a in ("phase", "focus")]
    for d, k in [(phase, "manifest"), (focus, "focus_manifest")]:
        assert reader.sha(d / "7b/frozen_hashes.json") == cfg[k]
        reader.clean.verify(d / "7b")
    assert reader.sha(phase / "audit.json") == cfg["audit"]
    assert reader.sha(focus / "report.json") == cfg["report"]
    return phase, focus, sources(phase)[1]


def coverage(root):
    phase, focus, meta = data(root)
    cases = read(phase / "7b/cases.json")
    refs = {r["uid"]: r for r in read(phase / "audit.json")["rows"]}
    rows = []
    for uid, q in meta.items():
        r = dict(uid=uid, stem=normalized(q), task=q["task"], close={}, coverage={})
        times = {}
        for b in "AB":
            c = cases[uid + "_" + b]
            for a, seq in c["arms"].items():
                t = [c["times"][i] for i in seq]
                assert len(t) == 2 and t[0] < t[1] < q["t_query"]
                times[b + a] = t
                if q["evidence_intervals"]:
                    r["coverage"][b + a] = int(
                        all(
                            any(lo <= v <= hi for v in t)
                            for lo, hi in q["evidence_intervals"][b]
                        )
                    )
            for a, z in ("PQ", "UV"):
                r["close"][b + a] = int(
                    max(abs(x - y) for x, y in zip(times[b + a], times[b + z])) <= 0.5
                )
        if r["coverage"]:
            for a in "PUQV":
                assert (
                    sum(r["coverage"][b + a] for b in "AB")
                    == 2 * refs[uid]["coverage"][a]
                )
            for a, z in ("PQ", "UV"):
                r[a + "full"] = int(
                    all(r["coverage"][b + j] for b in "AB" for j in [a, z])
                )
        rows.append(r)
    stats = {}
    for task in ("HSR", "EOR"):
        part = [r for r in rows if r["task"] == task]
        ann = [r for r in part if r["coverage"]]
        stats[task] = dict(
            n=len(part),
            annotated=len(ann),
            close={a: sum(r["close"][b + a] for r in part for b in "AB") for a in "PU"},
            full=dict(Counter(str(r["Pfull"]) + str(r["Ufull"]) for r in ann)),
        )
    write(root / "inputs.json", dict(design=DESIGN, rows=rows, stats=stats))
    print(stats)


def summarize(rows):
    keys = [r["stem"] for r in rows]
    scores = {a: np.stack([r["scores"][a] for r in rows]) for a in "PUQVFT"}
    for a, b, c in ("PQF", "UVT"):
        scores[a + b] = scores[a] * scores[b]
        scores[a + b + c] = scores[a + b] * scores[c]
        scores[a + "xor"] = abs(scores[a] - scores[b])
    totals = {a: float(v.sum() / 720) for a, v in scores.items()}
    tests = {
        a + "-" + b: contrast(keys, scores[a] - scores[b])
        for a, b in [
            ("P", "U"),
            ("Q", "V"),
            ("PQ", "UV"),
            ("PQF", "UVT"),
            ("Pxor", "Uxor"),
            ("F", "T"),
        ]
    }
    groups = {}
    for i, r in enumerate(rows):
        label = str(r["Pfull"]) + str(r["Ufull"]) if r["coverage"] else "missing"
        g = groups.setdefault(label, dict(n=0, PQ=0, UV=0))
        g["n"] += 1
        for a in ("PQ", "UV"):
            g[a] += float(scores[a][i].mean())
    return dict(
        n=len(rows), stems=len(set(keys)), totals=totals, tests=tests, groups=groups
    )


def run(root):
    phase, focus, meta = data(root)
    refs = []
    for exp in [phase, focus]:
        assert read(exp / "7b/control/queue_status.json")["state"] == "complete"
        rep = read(exp / "report.json")
        assert rep["complete"]
        refs.append({r["uid"]: r for r in rep["rows"]})
    rows = read(root / "inputs.json")["rows"]
    assert len(rows) == len(meta) == len(set(r["uid"] for r in rows)) == 142
    for r in rows:
        uid = r["uid"]
        q = meta[uid]
        scores = {}
        for path, mapping, ref in zip([phase, focus], ["PUQV", "FT"], refs):
            for b in "AB":
                out = read(path / "7b/shards/s0" / (uid + "_" + b + ".json"))
                gold = ord(q["answer_" + b.lower()]) - 65
                for a, arm in zip(mapping, "PUQV"):
                    raw = out[arm]["raw"]
                    assert (
                        len(raw) == len(q["options"])
                        and out[arm]["image_tokens"] == 168
                    )
                    scores[a] = scores.get(a, 1) * credit(raw, gold)
                    if b == "B":
                        assert abs(scores[a].mean() - ref[uid]["correct"][arm]) < 1e-12
        r["scores"] = scores
    stats = {
        task: summarize([r for r in rows if r["task"] == task])
        for task in ["HSR", "EOR"]
    }
    for task, v in stats.items():
        primary = read(phase / "report.json")["stats"][task]["correct"]
        for a, b in ("PU", "QV"):
            x, y = v["tests"][a + "-" + b], primary["tests"][b]
            for key in ("ci95", "sign_p", "mean"):
                np.testing.assert_allclose(x[key], y[key], atol=1e-10)
        print(task, v["totals"], v["tests"]["PQ-UV"], v["groups"])
    t = stats["HSR"]["tests"]["PQ-UV"]
    passed = t["sign_p"] < 0.05 and t["ci95"][0] > 0 and t["tie_range"][0] > 0
    for r in rows:
        r["scores"] = {
            a: np.packbits(x).tobytes().hex() for a, x in r["scores"].items()
        }
    write(
        root / "report.json",
        dict(
            complete=True,
            passed=passed,
            design=DESIGN,
            phase_sha=reader.sha(phase / "report.json"),
            stats=stats,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    {"coverage": coverage, "report": run}[sys.argv[1]](Path(sys.argv[2]))
