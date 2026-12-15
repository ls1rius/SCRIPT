"""Offline paired differences on all 4 Hz arrivals. Never a single-stream policy."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.decode_order_extension import raster
from script.run_order_extension import read, reader, verify, write


def frames(path, end):
    with av.open(str(path)) as v:
        v.streams.video[0].thread_count = 2
        j = 0
        for frame in v.decode(video=0):
            if frame.time >= end:
                break
            if frame.time + 1e-8 >= j / 4:
                yield frame.time, raster(frame)
                j += 1


def audit(job):
    root, out, q = job
    cv2.setNumThreads(1)
    pair = q["pair_id"]
    handles, checkpoints, archived = [], [], []
    for branch in "AB":
        f = root / q["video_" + branch.lower()]
        file = root / "decoded" / (pair + "_" + branch)
        c = read(file.with_suffix(".json"))
        assert reader.sha(f) == c["video_sha256"]
        assert reader.sha(file.with_suffix(".npy")) == c["sha"]
        checkpoints.append(c)
        archived.append(
            np.load(file.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
        )
        handles.append(frames(f, q["t_query"]))
    a, b = checkpoints
    assert all(a[k] == b[k] for k in ["ordinals", "times", "observations", "arms"])
    positions = {i: k for k, i in enumerate(a["ordinals"])}
    times, scores = [], []
    for i, ((t, x), (u, y)) in enumerate(zip(*handles, strict=True)):
        assert abs(t - u) < 1e-8
        if i in positions:
            k = positions[i]
            assert t == a["times"][k] and all(
                np.array_equal(img, old[k]) for img, old in zip([x, y], archived)
            )
        times.append(t)
        # Frame-level differences before and after 4x4 area pooling.
        z, w = (
            cv2.resize(img, (84, 49), interpolation=cv2.INTER_AREA) for img in (x, y)
        )
        scores.append(
            [cv2.norm(s, r, cv2.NORM_L1) / s.size for s, r in [(x, y), (z, w)]]
        )
    assert len(scores) == a["observations"]
    arms = {
        arm: [a["ordinals"][i] for i in a["arms"][arm]]
        for arm in ["plain", "spread16", "spread8", "demand8"]
    }
    write(
        out / (pair + ".json"),
        {"pair": pair, "times": times, "scores": scores, "arms": arms},
    )
    return pair, len(scores)


def summarize(root, out):
    diagnostics = read(root / "distinction.json")["fresh"]["rows"]
    rows = []
    for row in diagnostics:
        d = read(out / (row["pair"] + ".json"))
        raw, score = np.array(d["scores"]).T
        assert sum(raw[d["arms"]["plain"]] > 0) == row["different_images"]
        peaks = {arm: float(max(score[ii])) for arm, ii in d["arms"].items()}
        peaks.update(stream=float(max(score)))
        rows.append(
            {
                "pair": d["pair"],
                "peaks": peaks,
                "correct": row["correct"],
                "same": row["same_answer"],
                "orientation": row["contrasts"][0],
                "n": len(raw),
            }
        )
    result = {"rows": rows, "cutoffs": {}}
    for t in [1, 5, 10, 20]:
        groups = {}
        for r in rows:
            p = r["peaks"]
            group = next(
                (a for a in ["plain", "spread16", "stream"] if p[a] >= t), "below"
            )
            groups.setdefault(group, []).append(r)
        result["cutoffs"][str(t)] = {
            a: {
                "n": len(g),
                "same": sum(r["same"] for r in g),
                "correct": sum(r["correct"] for r in g),
                "positive": sum(r["orientation"] > 0.001 for r in g),
            }
            for a, g in groups.items()
        }
    write(out / "report.json", result)
    print(json.dumps(result["cutoffs"]))


def main(root, out):
    spec, _, meta = verify(root)
    assert len(spec["fresh"]) == 60
    out.mkdir(exist_ok=True)
    jobs = [
        (root, out, meta[i])
        for i in spec["fresh"]
        if not (out / (i + ".json")).exists()
    ]
    with ProcessPoolExecutor(4) as pool:
        for item in pool.map(audit, jobs):
            print(*item, flush=True)
    summarize(root, out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
