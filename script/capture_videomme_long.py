"""One-Hz tapes for the Video-MME long videos (see the manifest design.json). No question text."""

import argparse
import io
import json
import shutil
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_jitter import read, reader, write
from script.capture_recent_video import COUNT_FIELD, HEADER, HEIGHT, WIDTH, encode

BASE = "https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main/"
EXCLUDE = {"9tBsMSDoDqk", "AeEYQ62t8hA", "Xjf5N9S3jAA", "_T2Avd3tFHc", "k2FIFQIYBvA"}


def remote(name):
    sys.path.insert(0, str(MANIFEST))
    from listing import Remote

    return io.BufferedReader(Remote(BASE + name), 16 << 20)


def one(job):
    root, chunk, key, member = job
    done = root / (key + ".capture.json")
    if done.exists():
        return read(done)
    f = root / (key + ".tape")
    tick = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            raw = Path(tmp) / "movie.mp4"
            with zipfile.ZipFile(remote(chunk)) as z, z.open(member) as src, raw.open("xb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
            fetched = time.monotonic() - tick
            dense = Path(tmp) / "stream"
            with av.open(str(raw)) as video, dense.open("xb") as out:
                track = video.streams.video[0]
                track.thread_count = 4
                track.thread_type = "AUTO"
                start, j = None, 0
                for frame in video.decode(track):
                    if frame.time is None:
                        continue
                    if start is None:
                        start = frame.time
                    t = frame.time - start
                    if t < j:
                        continue
                    if int(t) != j:
                        raise ValueError(f"gap at {j}: frame time {t:.3f}")
                    packet = encode(frame.reformat(width=WIDTH, height=HEIGHT, format="rgb24").to_image(),
                                    round(t * 1000))
                    size = 8 + HEADER.unpack_from(packet)[1]
                    out.write(COUNT_FIELD.pack(size))
                    out.write(packet[:size])
                    j += 1
            source_bytes = raw.stat().st_size
            dense.rename(f)
        row = dict(at=reader.now(), key=key, chunk=chunk, n=j, sha=reader.sha(f), source_bytes=source_bytes,
                   fetch_seconds=fetched, total_seconds=time.monotonic() - tick)
    except Exception as e:  # recorded, not dropped
        row = dict(at=reader.now(), key=key, chunk=chunk, failed=repr(e), total_seconds=time.monotonic() - tick)
    write(done, row)
    print(json.dumps(row), flush=True)
    return row


def run(d, workers):
    global MANIFEST
    MANIFEST = d
    chunks = read(d / "chunks.json")
    rows = [json.loads(l) for l in (d / "test.jsonl").read_text().splitlines()]
    keys = sorted({r["videoID"] for r in rows if r["duration"] == "long"} - EXCLUDE)
    assert len(keys) == 295
    where = {k: (n, m["path"]) for n, v in chunks.items() for k, m in v["members"].items()}
    root = d / "tapes"
    root.mkdir(exist_ok=True)
    jobs = [(root, *where[k][:1], k, where[k][1]) for k in keys]
    out = []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(d),)) as pool:
        for fut in as_completed([pool.submit(one, j) for j in jobs]):
            out.append(fut.result())
    ok = [r for r in out if "failed" not in r]
    write(d / "captures.json", sorted(out, key=lambda r: r["key"]))
    write(d / "capture_seal.json", dict(at=reader.now(), captured=len(ok), failed=len(out) - len(ok),
                                       arrivals=sum(r["n"] for r in ok), captures=reader.sha(d / "captures.json")))


def _init(d):
    global MANIFEST
    MANIFEST = Path(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    run(a.manifest.resolve(), a.workers)
