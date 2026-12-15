"""Derive separate pre-query frames and supplied visual exemplars in a single decode."""

from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool
import sys, math
import numpy as np
import av, cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_nlq_overlap import DATA, NLQ, read, reader, write

DESIGN = "1ec469b966cb94cd2e0c7cec445002187a1a8f7021914fcc9859a17fdd0da8f4"


def collect(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    mapping = DATA / "uid_to_ego4d.json"
    labels = NLQ / "vq_val.json"
    assert reader.sha(mapping) == cfg["mapping"] and reader.sha(labels) == cfg["labels"]
    index = defaultdict(list)
    for u, m in read(mapping).items():
        if (DATA / "videos" / (u + ".mp4")).is_file():
            s = m["starting_sec"] * 30
            assert s == int(s) and m["ending_sec"] * 30 == s + 5400
            index[m["video_uid"]].append((int(s), u))
    rows = {}
    for v in read(labels)["videos"]:
        k = v["video_uid"]
        if not index[k]:
            continue
        for c in v["clips"]:
            for i, a in enumerate(c["annotations"]):
                for j, q in a["query_sets"].items():
                    if not q["is_valid"] or not q["response_track"]:
                        continue
                    track = q["response_track"]
                    crop = q["visual_crop"]
                    t = q["query_video_frame"]
                    y = crop["video_frame_number"]
                    frames = [r["video_frame_number"] for r in track]
                    if None in [t, y, *frames] or y <= t:
                        continue
                    candidates = sorted(
                        (s, u)
                        for s, u in index[k]
                        if s <= min(frames) <= max(frames) < t < s + 5400
                    )
                    choices = sorted((s, u) for s, u in index[k] if s <= y < s + 5400)
                    if not candidates or not choices:
                        continue
                    s, u = candidates[0]
                    b, w = choices[0]
                    assert (
                        frames == sorted(set(frames))
                        and c["clip_fps"] == 5
                        and crop["rotation"] == 0
                    )
                    uid = f"{c['clip_uid']}_{i}_{j}"
                    assert uid not in rows
                    errors = [
                        abs(
                            c["video_start_frame"]
                            + 6 * r["frame_number"]
                            - r["video_frame_number"]
                        )
                        for r in [*track, crop]
                    ]
                    errors.append(
                        abs(c["video_start_frame"] + 6 * q["query_frame"] - t)
                    )
                    rows[uid] = dict(
                        video=k,
                        clip=u,
                        start=s,
                        limit=t - s,
                        n=(t - s + 29) // 30,
                        crop_clip=w,
                        crop_frame=y - b,
                        crop=crop,
                        track=track,
                        title=q["object_title"],
                        clock_error=max(errors),
                    )
    assert len(rows) == 182 and len({r["video"] for r in rows.values()}) == 58
    return rows


def bounds(c, w, h):
    x0, y0, x1, y1 = [
        int(np.clip(v, 0, dim))
        for v, dim in [
            (math.floor(c["x"] * w / c["original_width"]), w),
            (math.floor(c["y"] * h / c["original_height"]), h),
            (math.ceil((c["x"] + c["width"]) * w / c["original_width"]), w),
            (math.ceil((c["y"] + c["height"]) * h / c["original_height"]), h),
        ]
    ]
    if x1 <= x0 or y1 <= y0:
        raise ValueError("empty visual exemplar")
    return x0, y0, x1, y1


def extract(args):
    root, u, n, asks = args
    p = DATA / "videos" / (u + ".mp4")
    cv2.setNumThreads(1)
    by_frame = defaultdict(list)
    for key, i, crop in asks:
        by_frame[i].append((key, crop))
    out = root / "frames" / (u + ".npy")
    if n:
        stream = np.lib.format.open_memmap(
            out, mode="w+", dtype=np.uint8, shape=(n, 196, 336, 3)
        )
    crops = {}
    end = max([30 * (n - 1), *by_frame])
    count = 0
    with av.open(str(p)) as v:
        track = v.streams.video[0]
        track.thread_count = 2
        assert track.frames == 5400 and track.average_rate == 30
        for j, f in enumerate(v.decode(track)):
            assert abs(float(f.time) - j / 30) < 1e-4
            save = j % 30 == 0 and j < 30 * n
            if save or j in by_frame:
                rgb = f.to_ndarray(format="rgb24")
                h, w = rgb.shape[:2]
                if save:
                    stream[count] = cv2.resize(
                        rgb, (336, 196), interpolation=cv2.INTER_AREA
                    )
                    count += 1
                for key, c in by_frame.get(j, []):
                    x, y, a, b = bounds(c, w, h)
                    xx, yy = w - a, h - b
                    pair = np.stack([rgb[y:b, x:a], rgb[yy : h - y, xx : w - x]])
                    path = root / "exemplars" / (key + ".npy")
                    np.save(path, pair)
                    overlap = max(0, min(a, w - x) - max(x, xx)) * max(
                        0, min(b, h - y) - max(y, yy)
                    )
                    crops[key] = dict(
                        sha=reader.sha(path),
                        area=(b - y) * (a - x),
                        overlap=overlap / ((b - y) * (a - x)),
                        ratio=(w / h) / (c["original_width"] / c["original_height"]),
                    )
            if j == end:
                break
    assert j == end and count == n and len(crops) == len(asks)
    if n:
        stream.flush()
    return u, dict(
        source=reader.sha(p), n=n, sha=reader.sha(out) if n else None, crops=crops
    )


def prepare(root):
    rows = collect(root)
    write(root / "cases.json", rows)
    for name in ["frames", "exemplars"]:
        (root / name).mkdir()
    limits = defaultdict(int)
    asks = defaultdict(list)
    for uid, r in rows.items():
        limits[r["clip"]] = max(limits[r["clip"]], r["n"])
        asks[r["crop_clip"]].append((uid, r["crop_frame"], r["crop"]))
    jobs = [(root, u, limits[u], asks[u]) for u in sorted(set(limits) | set(asks))]
    info = {}
    print(
        len(rows),
        len(jobs),
        sum(limits.values()),
        max(r["clock_error"] for r in rows.values()),
        flush=True,
    )
    with Pool(5) as pool:
        for u, m in pool.imap_unordered(extract, jobs):
            info[u] = m
            write(root / "capture_progress.json", dict(done=len(info), total=len(jobs)))
    write(root / "capture.json", info)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
