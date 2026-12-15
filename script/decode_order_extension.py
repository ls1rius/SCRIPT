"""Read each branch until the query. Check the initial pilot against its original RGB."""

import hashlib
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write
from script_core.order_extension import States


def raster(frame):
    rgb = frame.to_ndarray(format="rgb24")
    h, w = rgb.shape[:2]
    ratio = min(336 / w, 196 / h)
    iw, ih = round(w * ratio), round(h * ratio)
    x, y = (336 - iw) // 2, (196 - ih) // 2
    canvas = np.zeros((196, 336, 3), dtype=np.uint8)
    canvas[y : y + ih, x : x + iw] = cv2.resize(
        rgb, (iw, ih), interpolation=cv2.INTER_AREA
    )
    return canvas


def decode(dest, path, uid, end, pilot, old):
    cv2.setNumThreads(1)
    state = States()
    previous = -1
    with av.open(str(path)) as video:
        video.streams.video[0].thread_count = 2
        for frame in video.decode(video=0):
            t = frame.time
            if t >= end:
                break
            if t + 1.0e-8 < state.count / 4:
                continue
            if t <= previous:
                raise ValueError(("timestamp", uid, t))
            state.push(t, memoryview(raster(frame)).cast("B"))
            previous = t
    if abs(state.count - 4 * end) > 2:
        raise ValueError(("sample count", uid, state.count, end))
    case, slots = state.finish()
    arr = np.stack(
        [np.frombuffer(s, dtype=np.uint8).reshape(196, 336, 3) for s in slots]
    )
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    case.update(id=uid, video_sha256=sha)
    if old:
        assert old["video_sha256"] == sha and len(old["times"]) == state.count
        ref = np.load(
            pilot / "frames" / f"{uid}.npy", allow_pickle=False, mmap_mode="r"
        )
        assert np.array_equal(arr, ref[case["ordinals"]])
        assert [old["times"][j] for j in case["ordinals"]] == case["times"]
        assert [case["ordinals"][j] for j in case["arms"]["spread16"]] == old["arms"][
            "spread16"
        ]
    file = dest / (uid + ".npy")
    np.save(file, arr, allow_pickle=False)
    case["sha"] = reader.sha(file)
    write(dest / (uid + ".json"), case)
    return state.count, len(arr)


def run(study):
    cohort = read(study / "cohort.json")
    pilot = Path(cohort["paths"][0])
    manifest = pilot / "meta/data.jsonl"
    assert reader.sha(manifest) == cohort["source_sha"]
    rows = {x["pair_id"]: x for x in map(json.loads, manifest.read_text().splitlines())}
    old = read(pilot / "cases.json")
    out = study / "decoded"
    out.mkdir(exist_ok=True)
    pending = {}
    for p in cohort["pilot"] + cohort["fresh"] + cohort["repeats"]:
        for b in "AB":
            uid = p + "_" + b
            path = (pilot if p in cohort["pilot"] else study) / rows[p][
                "video_" + b.lower()
            ]
            if (out / (uid + ".json")).exists():
                assert (
                    reader.sha(out / (uid + ".npy"))
                    == read(out / (uid + ".json"))["sha"]
                )
                continue
            pending[uid] = (out, path, uid, rows[p]["t_query"], pilot, old.get(uid))
    running = {}
    issues = {}
    with ProcessPoolExecutor(4) as pool:
        while pending or running:
            if (study / "STOP").exists():
                return
            ready = [uid for uid, j in pending.items() if j[1].exists()]
            for uid in ready[: max(0, 8 - len(running))]:
                running[pool.submit(decode, *pending.pop(uid))] = uid
            if running:
                done, _ = wait(running, timeout=10, return_when=FIRST_COMPLETED)
                for f in done:
                    uid = running.pop(f)
                    err = f.exception()
                    if err:
                        issues[uid] = repr(err)
                        print("error", uid, repr(err), flush=True)
                    else:
                        print(uid, *f.result(), flush=True)
            elif pending:
                if (study / "download.json").exists():
                    raise RuntimeError(("missing files", list(pending)))
                time.sleep(5)
            write(
                study / "decode_status.json",
                {
                    "at": reader.now(),
                    "pid": os.getpid(),
                    "pending": len(pending),
                    "running": len(running),
                    "issues": issues,
                },
            )
    if issues:
        raise RuntimeError(issues)
    assert len(list(out.glob("*.json"))) == 282
    write(
        study / "decoded.json",
        {"at": reader.now(), "branches": 282, "pilot_checked": 120},
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
