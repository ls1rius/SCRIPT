"""Aggregate three matched QA arms and compare read-weighted access to quality."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_adaptive_quality import ARMS, DESIGN, inputs, read, reader, write
from script.report_reference_mask import contrast


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    replay = read(root / "replay.json")
    fidelity = read(root / "fidelity.json")
    assert replay["complete"] and fidelity["complete"]
    src = (ROOT / spec["source"]).resolve()
    records = inputs(src)
    parts = {p for _, p, _ in records.values()}
    labels = {
        u: g
        for part in parts
        for u, g in read(
            Path(read(part / "protocol.json")["old"]) / "evaluation.json"
        ).items()
    }
    prev = read(ROOT / spec["web"] / "report.json")
    baseline = {r["uid"]: r for r in prev["rows"]}
    rows = []
    deltas = []
    for d in sorted(root.glob("qa-*")):
        reader.clean.verify(d)
        assert read(d / "control/queue_status.json")["state"] == "complete"
        f = d / "shards/s0"
        deltas.append(read(f / "gate.json")["delta"])
        for k, qs in read(d / "queries.json").items():
            _, _, orig = records[k]
            rec = fidelity["records"][k]
            for a in ARMS:
                assert reader.sha(d / a / k) == replay["records"][k]["hashes"][a]
            for u, q in qs.items():
                assert (
                    orig[u]["prompt"] == q["prompt"]
                    and k == labels[u]["video"] == baseline[u]["key"]
                )
                times = orig[u]["selections"]["low192"]
                pred = {a: baseline[u]["pred"][a] for a in ("base", "web192")}
                pos = rec["rows"][u]["pos"]
                high = {a: sum(rec["flags"][a][i] for i in pos) for a in rec["flags"]}
                z = read(f / (u + ".json"))
                assert tuple(z) == ARMS
                for a, x in z.items():
                    assert (
                        x["times"] == times == q["selections"][a]
                        and x["image_tokens"] == 1344
                        and "reuse" not in x
                    )
                    assert len(x["raw"]) == 4 and np.isfinite(x["raw"]).all()
                    pred[a] = "ABCD"[np.argmax(x["raw"])]
                ok = {a: int(p == labels[u]["answer"]) for a, p in pred.items()}
                rows.append(
                    {
                        "key": k,
                        "uid": u,
                        "short": baseline[u]["short"],
                        "ok": ok,
                        "pred": pred,
                        "high": high,
                    }
                )
    assert (
        len(rows) == len({r["uid"] for r in rows}) == 1096
        and len(deltas) == 4
        and max(deltas) <= 0.05
    )
    result = {"at": reader.now(), "complete": True, "gates": deltas, "rows": rows}
    for tag, subset in [("all", rows), ("short", [r for r in rows if r["short"]])]:
        scores = {a: sum(r["ok"][a] for r in subset) for a in subset[0]["ok"]}
        tests = {
            b: contrast(subset, {"adaptive": 1, b: -1})
            for b in ("random", "uniform", "base", "web192")
        }
        high = {a: sum(r["high"][a] for r in subset) for a in subset[0]["high"]}
        delta = contrast(
            [{"key": r["key"], "ok": r["high"]} for r in subset],
            {"adaptive": 1, "random": -1},
        )
        delta["pp"] /= 16
        delta["ci_pp"] = [v / 16 for v in delta["ci_pp"]]
        delta["unit"] = (
            "percentage of 16 images, histogram counts per-query differences"
        )
        result[tag] = {
            "n": len(subset),
            "totals": scores,
            "tests": tests,
            "high": high,
            "more_high": delta,
        }
        print(tag, result[tag])
    assert (
        result["all"]["totals"]["base"] == 460
        and result["all"]["totals"]["web192"] == 445
    )
    result["passed"] = all(
        r["ci_pp"][0] > 0 and r["video_sign_flip_p"] < 0.05
        for a, r in result["all"]["tests"].items()
        if a in ("random", "uniform")
    )
    write(root / "report.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
