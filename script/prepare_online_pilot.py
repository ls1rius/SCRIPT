"""Prepare independent counterfactual branches. Stored frames form an offline replay cache only."""

import hashlib
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from script_core.online_retention import (
    ChangePairs,
    hit,
    interventions,
    reservoir,
    spread,
)


def decode(job):
    root, r, b = job
    cv2.setNumThreads(1)
    path = root / r["video_" + b.lower()]
    mem = ChangePairs(16)
    images = []
    ts = []
    with av.open(str(path)) as video:
        video.streams.video[0].thread_count = 2
        for frame in video.decode(video=0):
            if frame.time >= r["t_query"]:
                break
            if frame.time + 1e-8 < len(ts) / 4:
                continue
            im = frame.to_ndarray(format="rgb24")
            mem.push(cv2.resize(im, (64, 40), interpolation=cv2.INTER_AREA))
            ts.append(frame.time)
            h, w = im.shape[:2]
            scale = min(336 / w, 196 / h)
            iw, ih = round(w * scale), round(h * scale)
            canvas = np.zeros((196, 336, 3), dtype=np.uint8)
            x, y = (336 - iw) // 2, (196 - ih) // 2
            canvas[y : y + ih, x : x + iw] = cv2.resize(
                im, (iw, ih), interpolation=cv2.INTER_AREA
            )
            images.append(canvas)
    n = len(ts)
    if (
        n < 16
        or abs(n - 4 * r["t_query"]) > 2
        or any(t2 <= t1 for t1, t2 in itertools.pairwise(ts))
    ):
        raise ValueError((path, n, r["t_query"]))
    # Online arms only depend on observations. Offline arms are constructed afterwards.
    arms = {
        "spread16": spread(n, 16),
        "spread32": spread(n, 32),
        "recent16": list(range(n - 16, n)),
        "random16": reservoir(n, 16, 1213),
        "change16": mem.indices(),
    }
    spans = r["evidence_intervals"][b]
    arms["oracle16"], arms["swap16"] = interventions(
        ts, spans, arms["spread16"], 20261213
    )
    arms["uniform16"] = [int((j + 0.5) * n / 16) for j in range(16)]
    assert all(
        len(set(idx)) == min(n, 32 if k == "spread32" else 16)
        for k, idx in arms.items()
    )
    uid = r["pair_id"] + "_" + b
    np.save(root / "frames" / f"{uid}.npy", np.array(images))
    case = {
        "id": uid,
        "question": r["question"],
        "options": r["options"],
        "times": ts,
        "arms": arms,
        "video_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    audit = {k: hit([ts[i] for i in indices], spans) for k, indices in arms.items()}
    audit["all"] = hit(ts, spans)
    return case, audit


def prepare(root):
    if (root / "frozen_hashes.json").exists():
        raise ValueError("Use a new experiment root")
    ids = json.loads((root / "pilot.json").read_text())
    rows = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    jobs = [(root, rows[i], b) for i in ids for b in "AB"]
    (root / "frames").mkdir(exist_ok=True)
    cases = {}
    audits = {}
    with ProcessPoolExecutor(4) as pool:
        for case, audit in pool.map(decode, jobs):
            cases[case["id"]] = case
            audits[case["id"]] = audit
            print(len(cases), case["id"], len(case["times"]), flush=True)
    totals = {
        k: sum(audits[i + "_A"][k] and audits[i + "_B"][k] for i in ids)
        for k in next(iter(audits.values()))
    }
    for name, obj in [
        ("cases", cases),
        ("coverage", {"pair_total": totals, "by_branch": audits}),
    ]:
        (root / f"{name}.json").write_text(json.dumps(obj, indent=2))
    print(totals)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
