"""Exploratory replay of deterministic clock routing. No new QA calls."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.report_reference_mask import contrast
from script.run_capacity_curve import read, reader, write
from script.run_clock_query import collect
from script_core.clock_query import target
from script_core.clock_route import retrieve


def summarize(rows):
    terms = {
        "routing192": {"hybrid192": 1, "k192": -1},
        "routing64": {"hybrid64": 1, "k64": -1},
        "capacity_clip": {"k192": 1, "k64": -1},
        "capacity_hybrid": {"hybrid192": 1, "hybrid64": -1},
        "interaction": {"hybrid192": 1, "hybrid64": -1, "k192": -1, "k64": 1},
        "clip_small": {"k192": 1, "k16": -1},
        "clip_donor": {"k192": 1, "rotated": -1},
        "hybrid_small": {"hybrid192": 1, "k16": -1},
    }
    return {
        "n": len(rows),
        "correct": {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]},
        "comparisons": {k: contrast(rows, t) for k, t in terms.items()},
    }


def run(curve, clock, untimed):
    roots = sorted((clock / "test").glob("part-*"))
    check = collect(roots)
    indexed = {r["uid"]: r for r in check}
    assert (
        indexed == {r["uid"]: r for r in read(clock / "test_report.json")["rows"]}
        and len(indexed) == 178
    )
    files = {uid: root for root in roots for uid in read(root / "evaluation.json")}
    anchors = {r["uid"]: r for r in read(untimed / "report.json")["rows"]}
    rows = []
    for src in sorted((curve / "test").glob("batch-*")):
        reader.clean.verify(src)
        p = read(src / "protocol.json")
        folder = Path(p["source"]) / "qa" / src.name / "shards/s0"
        labels = read(src / "evaluation.json")
        sources = read(src / "sources.json")
        for key, qs in read(src / "cases.json").items():
            times = bank(src / "states" / key / "compressed.bin")
            f = folder / f"{key}.retrieval.json"
            assert reader.sha(f) == sources[key]["score_sha"]
            sim = read(f)
            assert sim["uids"] == list(qs)
            for uid, s in zip(sim["uids"], sim["scores"], strict=True):
                stem = qs[uid]["prompt"].split("(A)")[0].strip()
                center = target(stem)
                assert (center is not None) == (uid in indexed)
                result = read(src / "shards/s0" / f"{uid}.json")
                if center is not None:
                    root = files[uid]
                    assert (
                        read(root / "cases.json")[key][uid]["prompt"]
                        == qs[uid]["prompt"]
                    )
                    assert labels[uid] == read(root / "evaluation.json")[uid]
                    c = read(root / "shards/s0" / f"{uid}.json")
                    for a, b in [("k16", "k16"), ("clip192", "k192")]:
                        assert c[a]["times"] == result[b]["times"]
                        np.testing.assert_allclose(
                            c[a]["raw"], result[b]["raw"], atol=0.05, rtol=0
                        )
                y = labels[uid]["answer"]
                pred = {}
                for k in ["k16", "k64", "k192", "rotated"]:
                    r = result[k]
                    assert (
                        r["times"] == qs[uid]["selections"][k]
                        and r["image_tokens"] == 1344
                        and len(r["raw"]) == 4
                        and np.isfinite(r["raw"]).all()
                    )
                    pred[k] = "ABCD"[np.argmax(r["raw"])]
                for k, old in [
                    ("k16", "timed_small"),
                    ("k192", "timed_matched"),
                    ("rotated", "timed_rotated"),
                ]:
                    assert pred[k] == anchors[uid]["pred"][old]
                for size in ("64", "192"):
                    grid = sources[key]["grids"]["k" + size]
                    scores = dict(zip(times, s, strict=True))
                    chosen = retrieve(
                        stem,
                        grid,
                        lambda scores=scores, grid=grid: [scores[t] for t in grid],
                    )
                    cached = result["k" + size] if center is None else c["clock" + size]
                    assert chosen == cached["times"]
                    pred["hybrid" + size] = "ABCD"[np.argmax(cached["raw"])]
                ok = {a: v == y for a, v in pred.items()}
                if center is not None:
                    for a, b in [
                        ("hybrid64", "clock64"),
                        ("hybrid192", "clock192"),
                        ("k192", "clip192"),
                        ("k16", "k16"),
                    ]:
                        assert ok[a] == indexed[uid]["ok"][b]
                rows.append(
                    {"key": key, "uid": uid, "center": center, "pred": pred, "ok": ok}
                )
    assert len(rows) == len({r["uid"] for r in rows}) == 1274
    return {
        "at": reader.now(),
        "exploratory": True,
        "all": summarize(rows),
        "clock": summarize([r for r in rows if r["center"] is not None]),
        "no_clock": summarize([r for r in rows if r["center"] is None]),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["curve", "clock", "untimed", "out"]:
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    data = run(a.curve, a.clock, a.untimed)
    write(a.out, data)
    for k in ("all", "clock", "no_clock"):
        print(k, data[k]["correct"])
        for c, r in data[k]["comparisons"].items():
            print(
                c, r["net"], np.round(r["ci_pp"], 2), round(r["video_sign_flip_p"], 5)
            )
