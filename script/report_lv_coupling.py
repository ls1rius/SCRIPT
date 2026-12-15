"""Score complementary draws as two outcomes, never as a prediction ensemble."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_frame_coupling import check
from script.check_missed_evidence import votes
from script.report_index_route import stat
from script.report_state_pair_query import fractional
from script.run_lv_coupling import DESIGN, inputs, read, reader, write


def per_question(view, gold, bounds):
    if not (
        len(view["original"]) == 4
        and view["image_tokens"] == 1344
        and np.isfinite(view["original"]).all()
        and np.isfinite(view["projected"]).all()
    ):
        raise ValueError("invalid output")
    x = np.asarray(view["original"])
    seq = view["presentation"]
    if len(seq) != 16 or seq != sorted(set(seq)):
        raise ValueError("timestamps")
    return (
        np.array(votes(view, gold)),
        float((4 * x[gold] - x.sum()) / 3),
        None if bounds is None else sum(bounds[0] <= t < bounds[1] for t in seq),
    )


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    d = root / "7b"
    f = d / "shards/s0"
    assert (
        read(d / "control/queue_status.json")["state"] == "complete"
        and read(f / "progress.json")["completed"] == 1097
    )
    check(root)
    jobs, banks, candidates, anchor = inputs(root)
    assert jobs == read(d / "queries.json") and candidates == read(
        d / "candidates.json"
    )
    assert (
        read(f / "gate.json")["delta"] <= 0.05
        and anchor["times"] == read(f / "anchor.json")["matched"]["presentation"]
    )
    for k, p in banks.items():
        assert reader.sha(p) == reader.sha(d / "banks" / k)
    src = ROOT / cfg["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    labels = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    ann = ROOT / cfg["annotations"]
    assert reader.sha(ann) == cfg["sha"]
    bounds = {
        r["uid"]: r["interval"] for r in read(ann)["rows"] if r["interval"] is not None
    }
    rows = []
    rules = {a: [] for a in ("C", "D", "base")}
    for u, info in candidates.items():
        views = jobs["index_" + info["key"]][u]["views"]
        res = read(f / (u + ".json"))
        assert {a: r["presentation"] for a, r in res.items()} == views
        res["base"] = read(src / "7b/shards/s0" / ("KN_" + u + ".json"))["read"]
        assert (
            res["base"]["presentation"] == info["base"]
            and len({v["tokens"] for v in res.values()}) == 1
        )
        row = {"uid": u, "video": info["key"]}
        for key, buffer in rules.items():
            keys = [key + str(i) for i in range(2)] if key != "base" else ["base"] * 2
            y, gap, hits = zip(
                *(per_question(res[k], labels[u], bounds.get(u)) for k in keys),
                strict=True,
            )
            total = np.sum(y, axis=0)
            buffer.append(total)
            row[key] = {
                "ok": float(total[:24].mean() / 2),
                "margin": float(np.mean(gap)),
            }
            if u in bounds:
                row[key].update(hit=sum(v > 0 for v in hits), frames=sum(hits))
        if u in bounds:
            assert row["C"]["frames"] == row["D"]["frames"]
        rows.append(row)
    ks = [r["video"] for r in rows]
    y = {a: np.stack(v) for a, v in rules.items()}
    comparisons = {
        a + "_" + b: stat(ks, y[a] - y[b], 2)
        for a, b in [("D", "C"), ("D", "base"), ("C", "base")]
    }
    primary = comparisons["D_C"]["mean_rule"]
    summary = {
        "tests": comparisons,
        "passed": primary["p"] < 0.05 and primary["ci"][0] * primary["ci"][1] > 0,
        "n": len(rows),
        "correct": {a: float(v[:, :24].sum() / 48) for a, v in y.items()},
    }
    margin = np.array([r["D"]["margin"] - r["C"]["margin"] for r in rows])
    summary["margin_D_C"] = fractional(ks, margin / 100)
    summary["mean_abs_margin_difference"] = float(abs(margin).mean())
    annotated = [r for r in rows if "hit" in r["C"]]
    assert len(annotated) == 1089
    summary["localization"] = {
        "n": len(annotated),
        "hits": {a: sum(r[a]["hit"] for r in annotated) / 2 for a in y},
    }
    for tag in ("same", "D_more", "C_more"):
        z = [
            r
            for r in annotated
            if (
                "same"
                if r["C"]["hit"] == r["D"]["hit"]
                else "D_more"
                if r["D"]["hit"] > r["C"]["hit"]
                else "C_more"
            )
            == tag
        ]
        summary["localization"][tag] = {
            "n": len(z),
            "net": sum(r["D"]["ok"] - r["C"]["ok"] for r in z),
        }
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "stats": summary,
            "rows": rows,
        },
    )
    print(primary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
