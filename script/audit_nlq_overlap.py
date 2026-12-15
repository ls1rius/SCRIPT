"""Identify complete Ego4D NLQ intervals inside the available 180 s EgoSchema clips."""

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_jitter import read, reader, write

DATA = ROOT / "data/EgoSchema/egoschema"
NLQ = Path("/mnt/ssd2/hli/work/datasets/Ego4D/v2/annotations")


def inspect_video(uid):
    f = DATA / "videos" / (uid + ".mp4")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,start_time,duration,avg_frame_rate,r_frame_rate,nb_frames",
        "-of",
        "json",
        str(f),
    ]
    (stream,) = json.loads(subprocess.check_output(cmd))["streams"]
    return {"uid": uid, "stream": stream, "bytes": f.stat().st_size}


def gather(split, index):
    records = []
    counts = Counter()
    for v in read(NLQ / f"nlq_{split}.json")["videos"]:
        key = v["video_uid"]
        for clip in v["clips"]:
            for a, anno in enumerate(clip["annotations"]):
                for i, q in enumerate(anno["language_queries"]):
                    counts["items"] += 1
                    if not (q.get("query") or "").strip() or "video_start_sec" not in q:
                        continue
                    lo, hi = q["video_start_sec"], q["video_end_sec"]
                    if hi <= lo:
                        continue
                    counts["valid"] += 1
                    if key not in index:
                        continue
                    counts["same_source"] += 1
                    candidates = sorted(
                        (t, u) for t, end, u in index[key] if t <= lo and hi <= end
                    )
                    if not candidates:
                        continue
                    counts["covered"] += 1
                    counts["multiple"] += int(len(candidates) > 1)
                    t, u = candidates[0]
                    prompt = q["query"].strip()
                    records.append(
                        {
                            "id": f"{clip['clip_uid']}/{a}/{i}",
                            "video": key,
                            "clip": u,
                            "start": t,
                            "lo": lo - t,
                            "hi": hi - t,
                            "query": prompt,
                            "candidates": [u for _, u in candidates],
                        }
                    )
    assert len({r["id"] for r in records}) == len(records)
    counts["videos"] = len({r["video"] for r in records})
    counts["clips"] = len({r["clip"] for r in records})
    counts["duplicates"] = len(records) - len(
        {
            (
                r["video"],
                r["lo"] + r["start"],
                r["hi"] + r["start"],
                r["query"].casefold(),
            )
            for r in records
        }
    )
    return records, counts


def run(out):
    out.mkdir(exist_ok=True)
    index = defaultdict(list)
    paths = [DATA / "uid_to_ego4d.json", NLQ / "nlq_train.json", NLQ / "nlq_val.json"]
    for uid, x in read(paths[0]).items():
        if (DATA / "videos" / (uid + ".mp4")).is_file():
            index[x["video_uid"]].append((x["starting_sec"], x["ending_sec"], uid))
    data = {}
    summary = {}
    for split in ("train", "val"):
        data[split], summary[split] = gather(split, index)
    overlap = {r["video"] for r in data["train"]} & {r["video"] for r in data["val"]}
    clips = sorted({u for rows in data.values() for r in rows for u in r["candidates"]})
    write(out / "matches.json", data)
    print(summary, "overlap", len(overlap), "probe", len(clips), flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        meta = {m["uid"]: m for m in ex.map(inspect_video, clips)}

    def standard(s):
        return (
            abs(float(s["duration"]) - 180) <= 1 / 30
            and Fraction(s["avg_frame_rate"]) == Fraction(s["r_frame_rate"]) == 30
            and float(s["start_time"]) == 0
            and int(s["nb_frames"]) == 5400
        )

    anomalies = [u for u, m in meta.items() if not standard(m["stream"])]
    write(out / "media.json", meta)
    results = {
        "at": reader.now(),
        "sources": {str(p): reader.sha(p) for p in paths},
        "counts": summary,
        "overlap": sorted(overlap),
        "files": len(meta),
        "nonstandard": anomalies,
    }
    write(out / "report.json", results)
    print(len(anomalies), "nonstandard")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
