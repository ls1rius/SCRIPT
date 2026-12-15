"""Score reverse contrasts independently per branch before paired evaluation."""

from pathlib import Path
import sys, math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_reverse import (
    reader,
    read,
    write,
    baseline,
    audit,
    DESIGN,
    ARMS,
    ALL,
    sources,
)
from script.check_twin_orientation import independent, rules
from script.report_twin_orientation import test
from script.report_twin_ledger import normalized
from script.audit_twin_ties import ORDER
from script.audit_lv_answers import verify


def choice(x, gold):
    top = np.flatnonzero(x == x.max())
    result = (ORDER[np.arange(720), np.isin(ORDER, top).argmax(1)] == gold).astype(int)
    assert abs(result.mean() - rules(x, gold).mean()) < 1e-10
    return result


def evaluate(q, sides, arms):
    gold = [ord(q["answer_" + b]) - 65 for b in "ab"]
    assert gold[0] != gold[1]
    scores = []
    for fwd, rev in sides:
        logits = {}
        for a in arms:
            p, b = [independent(s[a]["raw"]) for s in [fwd, rev]]
            logits.update({a: p, a + "r": b, a + "s": p + b, a + "d": p - b})
        scores.append(logits)
    x, y = scores
    paired = {}
    single = {}
    assignment = {}
    for a in x:
        l, r = [choice(v[a], g) for v, g in zip(scores, gold)]
        paired[a] = l * r
        single[a] = float(l.mean() + r.mean())
        bias = x[a][gold] - y[a][gold]
        assignment[a] = 0.5 + 0.5 * float(np.sign(bias[0] - bias[1]))
        # Recompute with the option alphabet only.
        assert (
            abs((rules(x[a], gold[0]) * rules(y[a], gold[1])).mean() - paired[a].mean())
            < 1e-10
        )
    for a in arms:

        def mix(z, t):
            return (choice(z[a], t) + choice(z[a + "r"], t)) / 2

        paired[a + "m"] = mix(x, gold[0]) * mix(y, gold[1])
        single[a + "m"] = (single[a] + single[a + "r"]) / 2
    return paired, single, assignment


def comparisons(group, phases):
    keys = [x[0] for x in group]
    matrix = {a: np.stack([v[1][a] for v in group]) for a in group[0][1]}
    tests = {}
    for a, b in phases:
        for i, j in [
            (a + "d", a),
            (a + "d", a + "s"),
            (a + "d", b + "d"),
            (b + "d", b),
            (a, a + "m"),
            (a + "m", b + "m"),
            (a, b),
            (a + "d", b),
        ]:
            diff = matrix[i] - matrix[j]
            t = test(keys, diff)
            x = np.rint(diff.sum(1) * 4).astype(int)
            div = math.gcd(2880, *map(int, x))
            verify(
                keys,
                x // div,
                2880 // div,
                dict(net=t["net"], p=t["sign_p"], ci=np.array(t["ci95"]) * 100),
            )
            tests[i + "-" + j] = t
    return dict(
        n=len(keys),
        stems=len(set(keys)),
        both={a: float(v.sum() / 720) for a, v in matrix.items()},
        tests=tests,
        single={a: sum(v[2][a] for v in group) for a in group[0][2]},
        assignment={a: sum(v[3][a] for v in group) for a in group[0][3]},
    )


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    prior = baseline(root)
    audit(root)
    _, meta = sources(prior)
    seconds = []
    peaks = []
    for p in [prior, root]:
        d = p / "7b"
        assert read(d / "control/queue_status.json")["state"] == "complete"
        progress = read(d / "shards/s0/progress.json")
        assert progress["completed"] == progress["planned"] == 284
        peaks.append(progress["peak_mib"])
        seconds.append(0.0)
    reference = read(prior / "report.json")
    assert reference["complete"]
    anchor = read(root / "7b/protocol.json")["first_anchor"]
    rows = []
    tasks = {"HSR": [], "EOR": []}
    anchor_seen = 0
    for u, q in meta.items():
        sides = []
        for b in "AB":
            k = u + "_" + b
            f, r = [read(p / "7b/shards/s0" / (k + ".json")) for p in (prior, root)]
            assert list(f) == ARMS and list(r) == ALL
            assert len({v["tokens"] for out in [f, r] for v in out.values()}) == 1
            for i, out in enumerate([f, r]):
                for val in out.values():
                    assert val["image_tokens"] == 168 and len(val["raw"]) == len(
                        q["options"]
                    )
                    seconds[i] += val["seconds"] or 0
            if k == anchor:
                anchor_seen += 1
                assert np.array_equal(
                    independent(f["P"]["raw"]), independent(r["anchor"]["raw"])
                )
            else:
                assert r["anchor"]["raw"] == r["P"]["raw"] and r["P"]["seconds"] is None
            sides.append((f, r))
        both, single, assign = evaluate(q, sides, ARMS)
        tasks[q["task"]].append((normalized(q), both, single, assign))
        rows.append(
            dict(
                uid=u,
                task=q["task"],
                both={a: float(v.mean()) for a, v in both.items()},
                single=single,
                assignment=assign,
            )
        )
    assert anchor_seen == 1
    stats = {k: comparisons(v, ["PU", "QV"]) for k, v in tasks.items()}
    for k, g in stats.items():
        for a in ARMS:
            assert (
                abs(g["both"][a] - reference["stats"][k]["correct"]["totals"][a]) < 1e-8
            )
    tests = stats["EOR"]["tests"]
    passed = all(
        tests[k]["sign_p"] < 0.05 and tests[k]["ci95"][0] > 0
        for k in ["Pd-P", "Pd-Ps", "Qd-Q", "Qd-Qs"]
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            passed=passed,
            design=DESIGN,
            stats=stats,
            rows=rows,
            seconds=seconds,
            peak_mib=peaks,
        ),
    )
    print(passed, stats["EOR"]["both"])


def selftest(root):
    from script.report_twin_orientation import inputs

    src, meta, _ = inputs(root)
    ref = read(root / "report.json")
    tasks = {"HSR": [], "EOR": []}
    for u, q in meta.items():
        sides = []
        for b in "AB":
            r = read(src / "7b/shards/s0" / (u + "_" + b + ".json"))
            sides.append((r, dict(P=r["B"], U=r["U"])))
        tasks[q["task"]].append((normalized(q), *evaluate(q, sides, "PU")))
    for task, v in tasks.items():
        stats = comparisons(v, ["PU"])
        orig = ref["summary"][task]
        for a, b in [
            ("P", "P"),
            ("Pr", "B"),
            ("Pd", "anti"),
            ("Ps", "sym"),
            ("Pm", "random"),
            ("U", "U"),
        ]:
            assert stats["both"][a] == orig["both"][b]
            np.testing.assert_allclose(stats["single"][a], orig["branch"][b])
        assert stats["tests"]["Pd-P"]["sign_p"] == orig["tests"]["P-anti"]["sign_p"]
    print("verified on 4 Hz archived scores")


if __name__ == "__main__":
    {"report": report, "selftest": selftest}[sys.argv[1]](Path(sys.argv[2]).resolve())
