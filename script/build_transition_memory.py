"""Independently read only finished and verified local LVBench archive downloads."""

import argparse
import fcntl
import hashlib
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write
from script_core.long_memory import HEIGHT, WIDTH
from script_core.transition_memory import LIVE_LIMIT, MODES, TransitionMemory


def decode(file, key, dest, archive):
    state = TransitionMemory(key)
    with av.open(str(file)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 4
        stream.thread_type = "AUTO"
        first = None
        due = 0
        for frame in video.decode(stream):
            if first is None:
                first = frame.time
            t = frame.time - first
            if t < due:
                continue
            due = int(t) + 1
            im = frame.reformat(width=WIDTH, height=HEIGHT, format="rgb24").to_image()
            state.push(im, round(t * 1000))
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        p = Path(tmp) / key
        p.mkdir()
        meta = {
            "key": key,
            "samples": state.n,
            "archive": archive,
            "seconds": t,
            "short": state.n < 769,
            "limit": LIVE_LIMIT,
            "hashes": {},
        }
        if not meta["short"]:
            for name in MODES:
                buf = state.serialize(name)
                meta["hashes"][name] = hashlib.sha256(buf).hexdigest()
                if name != "first":
                    (p / (name + ".bin")).write_bytes(buf)
        write(p / "meta.json", meta)
        p.rename(dest)
    print(reader.now(), archive, key, state.n, flush=True)


def process(f, source, out, batch, info, expected):
    # One open FD retains the verified read-only stream even if scratch is unlinked.
    with f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError("bad sha")
        with zipfile.ZipFile(f) as z:
            movies = {
                Path(i.filename).stem: i
                for i in z.infolist()
                if i.filename.endswith(".mp4")
            }
            assert sorted(movies) == sorted(expected)
            for key, item in movies.items():
                if (out / "STOP").exists():
                    return
                dest = out / "states" / key
                if dest.exists():
                    continue
                if shutil.disk_usage(out).free < item.file_size + 20 * 2**30:
                    raise RuntimeError("disk")
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    file = Path(tmp) / "sample.mp4"
                    with file.open("xb") as w, z.open(item) as r:
                        shutil.copyfileobj(r, w, 2**20)
                    decode(file, key, dest, batch)
    write(out / f"packed-{batch}.json", {"at": reader.now(), "videos": expected})


def main(source, out):
    (out / "states").mkdir(exist_ok=True)
    archives = read(source / "archives.json")
    members = read(source / "members.json")
    plan = read(out / "design.json")
    todo = set(plan["archives"])
    jobs = {}
    issue = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while todo or jobs:
            if (out / "STOP").exists():
                return
            for batch, job in list(jobs.items()):
                if job.done():
                    del jobs[batch]
                    try:
                        job.result()
                    except (
                        OSError,
                        ValueError,
                        RuntimeError,
                        AssertionError,
                        zipfile.BadZipFile,
                    ):
                        issue[batch] = traceback.format_exc()
                        print(issue[batch], flush=True)
            for b in sorted(todo):
                path = source / (b + ".zip.part")
                if (out / f"packed-{b}.json").exists():
                    todo.remove(b)
                elif (
                    path.exists()
                    and path.stat().st_size == archives[b]["size"]
                    and len(jobs) < 3
                ):
                    print(reader.now(), "processing", b, flush=True)
                    jobs[b] = pool.submit(
                        process,
                        path.open("rb"),
                        source,
                        out,
                        b,
                        archives[b],
                        members[b],
                    )
                    todo.remove(b)
                elif not path.exists() and (
                    (source / f"packed-{b}.json").exists()
                    or (source / "packing.json").exists()
                ):
                    todo.remove(b)
                    issue[b] = "not available"
            write(
                out / "capture_status.json",
                {
                    "at": reader.now(),
                    "waiting": sorted(todo),
                    "running": sorted(jobs),
                    "issues": issue,
                },
            )
            if todo or jobs:
                time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with (args.out / "capture.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.series.resolve(), args.out.resolve())
