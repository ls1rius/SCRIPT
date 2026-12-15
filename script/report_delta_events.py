"""Check dictionary-coded retrieval with one common writes-per-pair constraint."""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_joint_readers import scale
from script.audit_open_events import NLQ, extract, read, reader, tokenize, words, write
from script_core.delta_events import MODES, ingest, unpack

DESIGN = "049a98f955fb24298e262cfb3504da6c1e881e3ceba3cffd31981c77f8bafcb2"


def build(lines, mode):
    b = bytearray(1024)
    times = Counter()
    refs = []
    for j, (t, x) in enumerate(lines):
        start = time.process_time_ns()
        v = ingest(b, mode, t, x)
        times["write_ns"] += time.process_time_ns() - start
        if v is not None:
            refs.append(v)
        if mode != "full" and j % 2 == 0:
            times["fallback"] += int(not any(b[897:899]))
        start = time.process_time_ns()
        rows = unpack(b)
        times["read_ns"] += time.process_time_ns() - start
        assert len(b) == 1024 and rows == refs[len(refs) - len(rows) :]
        assert len(refs) == (j + 1 if mode == "full" else (j + 1) // 2)
    times.update(writes=len(refs), retained=len(unpack(b)), arrivals=len(lines))
    return b, times


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = ROOT / read(root / "design.json")["source"]
    reference = read(src / "report.json")["rows"]
    cohort = {tuple(q["uid"]): q for q in reference}
    path = NLQ / "narration.json"
    assert reader.sha(path) == read(src / "design.json")["narration"]
    data = extract(path, {q["video"] for q in reference})
    d = root / "banks"
    d.mkdir(exist_ok=True)
    rows = []
    costs = {m: Counter() for m in MODES}
    for v in read(NLQ / "nlq_val.json")["videos"]:
        vid = v["video_uid"]
        if vid not in data:
            continue
        for c in v["clips"]:
            k = c["clip_uid"]
            start = c["video_start_frame"]
            lines = sorted(
                [
                    (z["timestamp_frame"] - start, tokenize(z["narration_text"]))
                    for z in data[vid]
                    if start <= z["timestamp_frame"] < c["video_end_frame"]
                ],
                key=lambda v: v[0],
            )
            lines = [r for r in lines if r[1]]
            banks = {}
            for m in MODES:
                b, cost = build(lines, m)
                costs[m].update(cost)
                dst = d / (k + "." + m)
                dst.write_bytes(b)
                banks[m] = unpack(dst.read_bytes())
            for j, a in enumerate(c["annotations"]):
                for i, q in enumerate(a["language_queries"]):
                    u = k, j, i
                    if u not in cohort:
                        continue
                    target = words(q["query"])
                    r = {"uid": u, "video": vid}
                    for m, b in banks.items():
                        ranked = sorted(
                            [(len(target & x) / len(x) ** 0.5, t) for t, x in b],
                            reverse=True,
                        )
                        hits = [
                            q["video_start_sec"] - 2
                            <= (t + start) / 30
                            <= q["video_end_sec"] + 2
                            for s, t in ranked
                        ]
                        r[m] = int(any(hits[:1]))
                        r[m + "_4"] = int(any(hits[:4]))
                    for m, a0 in [("raw", "raw"), ("hash", "full")]:
                        r[m] = cohort[u][a0]["top1"]
                    rows.append(r)
    assert len(rows) == len(cohort) == 1253
    keys = [r["video"] for r in rows]
    y = {
        m: np.array([r[m] for r in rows]) for m in rows[0] if m not in ("uid", "video")
    }
    tests = {
        f"{a}_{b}": scale(keys, y[a] - y[b], 1)
        for a, b in [
            ("full", "raw"),
            ("full", "hash"),
            ("change", "first"),
            ("change", "second"),
        ]
    }
    tests["change_average"] = scale(keys, 2 * y["change"] - y["first"] - y["second"], 2)
    counts = {m: int(v.sum()) for m, v in y.items()}
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "costs": costs,
            "counts": counts,
            "tests": tests,
            "rows": rows,
        },
    )
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
