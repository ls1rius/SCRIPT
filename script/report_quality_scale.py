"""Verify matched reader inputs, then evaluate the fixed 32B comparisons."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_double_grid import inputs
from script.read_quality_scale import CLASSES, DESIGN, read, reader, write
from script.report_reference_mask import contrast


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    prev = (ROOT / read(src / "design.json")["source"]).resolve()
    inputs0 = inputs(ROOT / read(prev / "design.json")["source"])
    parts = {p for _, p, _ in inputs0.values()}
    labels = {
        u: g
        for part in parts
        for u, g in read(
            Path(read(part / "protocol.json")["old"]) / "evaluation.json"
        ).items()
    }
    fid = read(src / "fidelity.json")["records"]
    base = {r["uid"]: r for r in read(src / "report.json")["rows"]}
    rec = read(src / "replay.json")["records"]
    reference = read(prev / "replay.json")["records"]
    rows = []
    deltas = []
    calls = 0
    for d in sorted(root.glob("qa-*")):
        reader.clean.verify(d)
        assert read(d / "control/queue_status.json")["state"] == "complete"
        f = d / "shards/s0"
        gate = read(f / "gate.json")
        assert gate["image_tokens"] == 1344 and len(set(gate["letters"])) == 4
        deltas.append(gate["delta"])
        progress = read(f / "progress.json")
        assert (
            progress["completed"]
            == progress["planned"]
            == read(d / "protocol.json")["questions"]
        )
        cnt = 0
        for k, qs in read(d / "queries.json").items():
            for a in CLASSES:
                h = reference[k]["hashes"][a] if a == "uniform" else rec[k][a]["sha"]
                assert reader.sha(d / a / k) == h
            for u, q in qs.items():
                expected = inputs0[k][2][u]
                assert (
                    expected["prompt"] == q["prompt"]
                    and k == base[u]["key"] == labels[u]["video"]
                )
                assert expected["selections"]["low192"] == q["times"]
                z = read(f / (u + ".json"))
                assert tuple(z) == tuple(CLASSES)
                pred = {}
                seen = {}
                for a, x in z.items():
                    sha = tuple(
                        fid[k]["rgb_sha"][a][i] for i in fid[k]["rows"][u]["pos"]
                    )
                    assert list(sha) == q["rgb"][a] and x["times"] == q["times"]
                    assert (
                        len(x["raw"]) == 4
                        and np.isfinite(x["raw"]).all()
                        and x["image_tokens"] == 1344
                    )
                    if sha in seen:
                        assert (
                            x["reuse"] == seen[sha] and x["raw"] == z[seen[sha]]["raw"]
                        )
                    else:
                        assert "reuse" not in x and x["seconds"] >= 0
                        seen[sha] = a
                        cnt += 1
                    pred[a] = "ABCD"[np.argmax(x["raw"])]
                ok = {a: int(v == labels[u]["answer"]) for a, v in pred.items()}
                ok.update({a + "_7": base[u]["ok"][a] for a in CLASSES})
                rows.append(
                    {
                        "uid": u,
                        "key": k,
                        "pred": pred,
                        "short": base[u]["short"],
                        "ok": ok,
                    }
                )
        assert cnt == progress["calls"]
        calls += cnt
    assert (
        len(rows) == len({r["uid"] for r in rows}) == 1096
        and len(deltas) == 2
        and max(deltas) <= 0.05
    )
    result = {
        "complete": True,
        "at": reader.now(),
        "gates": deltas,
        "calls": calls,
        "rows": rows,
    }
    for tag, subset in [("all", rows), ("short", [r for r in rows if r["short"]])]:
        totals = {a: sum(r["ok"][a] for r in subset) for a in subset[0]["ok"]}
        terms = {
            "uniform": {"target": 1, "uniform": -1},
            "greedy": {"target": 1, "greedy": -1},
            "greedy_minus_uniform": {"greedy": 1, "uniform": -1},
            "interaction": {"target": 1, "uniform": -1, "target_7": -1, "uniform_7": 1},
        }
        terms.update({"scale_" + a: {a: 1, a + "_7": -1} for a in CLASSES})
        tests = {a: contrast(subset, t) for a, t in terms.items()}
        result[tag] = {"n": len(subset), "totals": totals, "tests": tests}
        print(tag, totals, tests["uniform"])
    passed = {
        a: r["ci_pp"][0] > 0 and r["video_sign_flip_p"] < 0.05
        for a, r in result["all"]["tests"].items()
    }
    result["beats_uniform"] = passed["uniform"]
    result["supports_targeting"] = passed["uniform"] and passed["greedy"]
    write(root / "report.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
