"""Create a sequential audit tape from source, emitting only causally admitted packets."""

import argparse
import os
import shutil
import struct
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.run_online_pilot import read, reader, write
from script_core.long_memory import COUNT, HEIGHT, WIDTH, encode
from script_core.online_retention import spread

DESIGN = "352371470fa680869b3837c49390204a32793df4a1c7cd9358626989b5fc961a"


def capture(stream, out, key):
    with av.open(str(stream)) as video, out.open("xb") as tape:
        track = video.streams.video[0]
        track.thread_count = 4
        track.thread_type = "AUTO"
        first = None
        target = n = stored = 0
        for frame in video.decode(track):
            if frame.time is None:
                raise ValueError("missing timestamp")
            if first is None:
                first = frame.time
            t = frame.time - first
            if t < target:
                continue
            target = int(t) + 1
            if n in spread(n + 1, COUNT):
                img = frame.reformat(
                    width=WIDTH, height=HEIGHT, format="rgb24"
                ).to_image()
                buf = encode(img, round(t * 1000))
                size = 8 + struct.unpack_from("<I", buf, 4)[0]
                tape.write(struct.pack("<I", size))
                tape.write(buf[:size])
                stored += 1
            else:
                tape.write(bytes(4))
            n += 1
            if n % 300 == 0:
                if (out.parent / "STOP").exists():
                    raise RuntimeError("stopped")
                write(
                    out.parent / (key + ".progress.json"),
                    {
                        "at": reader.now(),
                        "pid": os.getpid(),
                        "arrivals": n,
                        "accepted": stored,
                    },
                )
    return n, stored


def one(job):
    series, study, k = job
    archive = study / (k + ".zip.part")
    ready = study / (k + ".zip.ready")
    while not ready.exists():
        if (study / "STOP").exists() or time.monotonic() - job_start > 2400:
            raise RuntimeError("no archive")
        time.sleep(8)
    spec = read(series / "archives.json")[k]
    assert reader.sha(archive) == spec["sha256"]
    (key,) = read(series / "members.json")[k]
    tape = study / (key + ".tape")
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=study) as tmp:
        (item,) = [i for i in z.infolist() if i.filename.endswith(".mp4")]
        assert (
            Path(item.filename).stem == key
            and shutil.disk_usage(study).free > item.file_size + 10 * 2**30
        )
        movie = Path(tmp) / "src.mp4"
        with z.open(item) as src, movie.open("xb") as dest:
            shutil.copyfileobj(src, dest, 2**20)
        n, stored = capture(movie, tape, key)
    meta = read(series / "states" / key / "metadata.json")
    assert n == meta["samples"]
    row = {
        "at": reader.now(),
        "key": key,
        "n": n,
        "accepted": stored,
        "sha": reader.sha(tape),
        "archive": spec["sha256"],
        "fixed": meta["hashes"]["compressed.bin"],
    }
    write(study / (key + ".capture.json"), row)
    return row


job_start = time.monotonic()
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    a = p.parse_args()
    assert reader.sha(a.study / "design.json") == DESIGN
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(one, [(a.series, a.study, k) for k in ["001", "002"]]))
    write(a.study / "captures.json", rows)
    print(rows)
