"""Exploratory positional and similarity analysis within four annotation-defined candidates."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_jitter import load, read, reader, write
from script.read_prefix_delay import video_interval
from script.report_jitter import stats


def analyze(root):
    assert read(root / "verified.json")["complete"]
    base = ROOT / read(root / "design.json")["source"]
    groups, _, gold, _ = load(base)
    rows = read(root / "report.json")["rows"]
    by_id = {r["uid"]: r for r in rows}
    records = []
    for chunk, cases in groups.items():
        for k, c in cases.items():
            data = read(base / chunk / "gpu-32/shards/s0" / f"{k}.json")["rows"]
            for u, q in c["asks"].items():
                if u not in by_id:
                    continue
                row = by_id[u]
                end = gold[u]["bounds"][1]
                rec = data[u]["R0"]
                gap = q["start"] - end
                assert 3 <= gap <= 31 and rec["n"] == end + gap and row["key"] == k
                scores = np.asarray(rec["scores"])
                start = len(scores) - gap - 1
                choices = scores[start : start + 4]
                assert len(choices) == 4 and start >= 160
                z = (choices - scores.mean()) / max(1e-8, scores.std())
                records.append(
                    {
                        "key": k,
                        "uid": u,
                        "argmax": int(np.argmax(choices)),
                        "ties": int((choices == choices.max()).sum()),
                        "zs": z.tolist(),
                    }
                )
    keys = [v["key"] for v in records]
    assert len(records) == 255
    result = {}
    for mode in ["U", "T"]:
        group = {"endpoints": stats(rows, {mode + "0": 1, mode + "3": -1})}
        for f in ("ok", "credit", "prob"):
            mat = np.asarray(
                [[by_id[v["uid"]][f][mode + str(j)] for j in range(4)] for v in records]
            )
            sel = np.array([v["argmax"] for v in records])
            best = mat[np.arange(len(mat)), sel]
            avg = mat.mean(axis=1)
            matched = []
            for i, v in enumerate(records):
                # Independent position resampling from all other questions of this video.
                others = [
                    sel[j]
                    for j, w in enumerate(records)
                    if v["key"] == w["key"] and i != j
                ]
                matched.append(float(mat[i, others].mean()) if others else float("nan"))
            use = np.isfinite(matched)
            group[f] = {
                "each": mat.mean(axis=0).tolist(),
                "selected": float(best.mean()),
                "uniform": float(avg.mean()),
                "vs_uniform": video_interval(keys, best - avg),
                "position_matched_n": int(use.sum()),
                "vs_matched": video_interval(
                    [k for i, k in enumerate(keys) if use[i]], (best - matched)[use]
                ),
            }
        result[mode] = group
    freqs = np.bincount([v["argmax"] for v in records], minlength=4).tolist()
    means = np.mean([v["zs"] for v in records], axis=0).tolist()
    write(
        root / "choices.json",
        {
            "at": reader.now(),
            "post_hoc": True,
            "counts": freqs,
            "score_z": means,
            "ties": sum(v["ties"] > 1 for v in records),
            "results": result,
            "records": records,
        },
    )
    print(freqs, means)
    for mode, z in result.items():
        for f in ["ok", "prob"]:
            x = z[f]
            print(
                mode,
                f,
                x["each"],
                x["selected"],
                x["uniform"],
                x["vs_uniform"]["ci"],
                x["position_matched_n"],
                x["vs_matched"]["mean"],
                x["vs_matched"]["ci"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    analyze(p.parse_args().out.resolve())
