"""Decompose chronological readout against independent uniform permutations."""

from pathlib import Path
import sys, itertools, hashlib, math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_focus import sources, read, reader, write
from script.report_twin_ledger import normalized, paired
from script.audit_twin_ties import ORDER

DESIGN = "a810d757b5a4df321c4635cb0e8e8b330e85e4e595e430fc58aaa7cb1c022113"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "report.json") == cfg["sha"]
    d = src / "7b"
    assert reader.sha(d / "cases.json") == cfg["cases"]
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    return src, sources(src)[1], read(d / "cases.json")


def branch(d, k, c, gold):
    path = d / "shards/s0" / (k + ".json")
    views = read(path)
    assert c["arms"]["P"] == c["arms"]["B"][::-1]
    assert len({v["tokens"] for v in views.values()}) == 1
    assert all(v["image_tokens"] == 168 for v in views.values())
    x = np.load(d / "frames" / (k + ".npy"))[c["arms"]["P"]]
    hashes = [hashlib.sha256(z.tobytes()).digest() for z in x]
    assert hashes[0] != hashes[1] or np.array_equal(*x)
    scores = {}
    for a, y in views.items():
        raw = np.array(y["raw"])
        z = raw - raw[0]
        v = np.rint(z * 256).astype(int)
        assert np.max(abs(v / 256 - z)) < 1e-6
        assert np.array_equal(v == v.max(), raw == raw.max())
        scores[a] = v
    scores["hash"] = scores["P" if hashes[0] <= hashes[1] else "B"]
    scores["sym"] = scores["P"] + scores["B"]
    scores["anti"] = scores["P"] - scores["B"]

    def correct(v):
        tied = np.flatnonzero(v == v.max())
        return (ORDER[np.arange(720), np.isin(ORDER, tied).argmax(1)] == gold).astype(
            int
        )

    return {a: correct(v) for a, v in scores.items()}, reader.sha(path)


def test(keys, mat):
    totals = mat.sum(0)
    y = paired(keys, mat.mean(1) * 4)
    for a in ["leave_stem_out", "ci95", "ci975"]:
        y[a] = [v / 4 for v in y[a]]
    y.update(
        mean=y["mean"] / 4,
        net=float(totals.mean()),
        tie_range=[float(totals.min()), float(totals.max())],
    )
    return y


def run(root):
    src, meta, cases = inputs(root)
    previous = {r["uid"]: r for r in read(src / "report.json")["rows"]}
    rows = []
    results = {}
    hashes = {}
    for uid, q in meta.items():
        arms = []
        for b in "AB":
            k = uid + "_" + b
            c = cases[k]
            assert q["options"] == c["options"] and q["question"] == c["question"]
            arm, hashes[k] = branch(
                src / "7b", k, c, "ABCDEF".index(q["answer_" + b.lower()])
            )
            arms.append(arm)
        x, y = arms
        both = {a: x[a] * y[a] for a in x}
        individual = {a: (x[a] + y[a]) / 2 for a in x}
        for a in "PDURB":
            np.testing.assert_allclose(both[a].mean(), previous[uid]["correct"][a])
            np.testing.assert_allclose(
                individual[a].mean(), previous[uid]["individual"][a]
            )
        both.update(
            random=(x["P"] + x["B"]) * (y["P"] + y["B"]) / 4,
            shared=(both["P"] + both["B"]) / 2,
        )
        individual["random"] = (individual["P"] + individual["B"]) / 2
        individual["shared"] = individual["random"]
        parts = dict(
            stable=both["P"] * both["B"],
            onlyP=both["P"] * (1 - both["B"]),
            onlyB=both["B"] * (1 - both["P"]),
            neither=(1 - both["P"]) * (1 - both["B"]),
        )
        results[uid] = (both, individual)
        rows.append(
            dict(
                uid=uid,
                task=q["task"],
                stem=normalized(q),
                **{
                    n: {a: float(v.mean()) for a, v in m.items()}
                    for n, m in [
                        ("both", both),
                        ("branch", individual),
                        ("parts", parts),
                    ]
                }
            )
        )
    summary = {}
    for task in ["HSR", "EOR"]:
        subset = [r for r in rows if r["task"] == task]
        keys = [r["stem"] for r in subset]
        mats = {
            a: np.stack([results[r["uid"]][0][a] for r in subset])
            for a in subset[0]["both"]
        }
        tests = {
            a + "-" + b: test(keys, mats[a] - mats[b])
            for a, b in [
                ("P", "random"),
                ("random", "U"),
                ("random", "D"),
                ("P", "hash"),
                ("P", "sym"),
                ("sym", "U"),
                ("P", "anti"),
                ("P", "B"),
                ("P", "U"),
            ]
        }
        totals = {
            n: {
                a: math.fsum(r[n][a] for r in subset) * (2 if n == "branch" else 1)
                for a in subset[0][n]
            }
            for n in ["both", "branch", "parts"]
        }
        summary[task] = dict(n=len(keys), stems=len(set(keys)), tests=tests, **totals)
        print(task, totals)
        for k, t in tests.items():
            print(k, t["net"], round(t["sign_p"], 5), np.round(t["ci95"], 4))
    passed = all(
        summary["HSR"]["tests"][k]["sign_p"] < 0.05
        and summary["HSR"]["tests"][k]["ci95"][0] > 0
        for k in ["P-random", "random-U"]
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            passed=passed,
            summary=summary,
            rows=rows,
            scores=hashes,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
