"""Download verified LVBench shards in bounded parallelism and keep only bounded replay states."""

import argparse
import fcntl
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import functools
import operator

import av

from script.run_online_pilot import read, reader, write
from script_core.long_memory import HEIGHT, WIDTH, Memory, load
from script_core.nested_memory import NestedMemory, load_nested
from script_core.variable_memory import ByteMemory, packet, unpack


def build(file, dest, key, batch):
    t0 = time.monotonic()
    raw, codec = Memory(False), Memory(True)
    variable = {"time": ByteMemory(False), "novel": ByteMemory(True)}
    # Preserve the first three archives for development, including partial 013.
    nested = NestedMemory() if batch not in {"001", "002", "013"} else None
    with av.open(str(file)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 4
        stream.thread_type = "AUTO"
        first = None
        next_second = 0
        for frame in video.decode(stream):
            if frame.time is None:
                raise ValueError("unknown frame timestamp")
            if first is None:
                first = frame.time
            ts = frame.time - first
            if ts < next_second:
                continue
            next_second = int(ts) + 1
            image = frame.reformat(
                width=WIDTH, height=HEIGHT, format="rgb24"
            ).to_image()
            buf = packet(image, round(ts * 1000))
            if nested is not None:
                nested.push(buf)
            for bank in variable.values():
                bank.push(buf)
            for mem in (raw, codec):
                mem.push(image, round(ts * 1000))
        expected = (
            float(stream.duration * stream.time_base) if stream.duration else None
        )
    if expected and abs(ts - expected) > max(3, expected * 0.01):
        raise ValueError(("duration mismatch", ts, expected))
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        p = Path(tmp) / key
        p.mkdir()
        for name, bank in variable.items():
            bank.save(p / (name + ".bin"))
            count, times, _ = unpack(p / (name + ".bin"))
            assert count == raw.n and len(times) == len(bank.packets)
        raw.save(p / "raw.bin")
        codec.save(p / "compressed.bin")
        n, t, _ = load(p / "raw.bin", False)
        m, u, fixed_images = load(p / "compressed.bin", True)
        assert n == m and set(t) <= set(u)
        extra = {}
        if nested is not None:
            path = p / "nested.mem"
            nested.save(path)
            samples, stamp, images = load_nested(path)
            assert samples == n and set(u) <= set(stamp)
            by_time = dict(zip(stamp, images))
            assert all(
                by_time[t].tobytes() == im.tobytes() for t, im in zip(u, fixed_images)
            )
            extra["nested"] = {
                "count": len(stamp),
                "sha256": reader.sha(path),
                "bytes": path.stat().st_size,
            }
        write(
            p / "metadata.json",
            {
                "key": key,
                "archive": batch,
                "seconds": ts,
                "samples": n,
                "counts": {name: len(bank.packets) for name, bank in variable.items()},
                "expected": expected,
                "wall": time.monotonic() - t0,
                "hashes": {x.name: reader.sha(x) for x in p.glob("*.bin")},
                **extra,
            },
        )
        p.rename(dest)
    return read(dest / "metadata.json")


def fetch(root, batch, metadata):
    local = root / (batch + ".zip.part")
    if not local.exists() or local.stat().st_size != metadata["size"]:
        if shutil.disk_usage(root).free < 20 * 2**30:
            raise RuntimeError("low disk")
        url = (
            "https://huggingface.co/datasets/lmms-eval/LVBench/resolve/main/"
            + metadata["path"]
        )
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "1800",
                "--retry",
                "3",
                "--retry-delay",
                "8",
                url,
                "-o",
                str(local),
            ],
            check=True,
        )
    if reader.sha(local) != metadata["sha256"]:
        raise ValueError("bad digest " + batch)
    return local


def run(root, workers=2):
    assert (
        reader.sha(root / "lv.jsonl")
        == "a3042f766f568d457e2a91a30cdcf32a886c5421226eefa98a006ffaae038d8f"
    )
    keys = {json.loads(l)["key"] for l in (root / "lv.jsonl").read_text().splitlines()}
    states = root / "states"
    states.mkdir(exist_ok=True)

    def process(batch):
        metadata = archives[batch]
        done = root / f"packed-{batch}.json"
        if done.exists():
            return
        if (root / "STOP").exists():
            return
        try:
            print(reader.now(), "fetch", batch, flush=True)
            archive = fetch(root, batch, metadata)
            rows = []
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    if not info.filename.endswith(".mp4"):
                        continue
                    key = Path(info.filename).stem
                    if key not in keys or not re.fullmatch(r"[\w-]+", key):
                        raise ValueError(key)
                    dest = states / key
                    if dest.exists():
                        row = read(dest / "metadata.json")
                        assert row["archive"] == batch
                    else:
                        if (root / "STOP").exists():
                            return
                        print(reader.now(), "decode", key, flush=True)
                        with tempfile.TemporaryDirectory(dir=root) as tmp:
                            file = Path(tmp) / "source.mp4"
                            if (
                                shutil.disk_usage(root).free
                                < info.file_size + 10 * 2**30
                            ):
                                raise RuntimeError("low disk")
                            with z.open(info) as src, file.open("xb") as stream:
                                shutil.copyfileobj(src, stream, 2**20)
                            row = build(file, dest, key, batch)
                    print(row, flush=True)
                    rows.append(row)
            if not rows:
                raise ValueError("no movies")
            write(done, rows)
            archive.unlink()  # only our verified scratch download, never a source dataset
        except (
            OSError,
            ValueError,
            subprocess.CalledProcessError,
            RuntimeError,
            zipfile.BadZipFile,
            AssertionError,
        ):
            traceback.print_exc()
            write(
                root / f"issue-{batch}.json",
                {"at": reader.now(), "error": traceback.format_exc()},
            )

    archives = read(root / "archives.json")
    members = read(root / "members.json")
    assert set(members) == set(archives) and sorted(
        functools.reduce(operator.iadd, members.values(), [])
    ) == sorted(keys)
    todo = sorted(archives, key=lambda b: len(members[b]))
    order = []
    while todo:
        order.append(todo.pop(0))
        if todo:
            order.append(todo.pop())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(process, order))
        if not (root / "STOP").exists():
            retry = [b for b in order if not (root / f"packed-{b}.json").exists()]
            list(pool.map(process, retry))
    if (root / "STOP").exists():
        return
    write(
        root / "packing.json",
        {
            "at": reader.now(),
            "missing": sorted(keys - {p.name for p in states.iterdir()}),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=Path, required=True)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = ap.parse_args()
    root = args.series.resolve()
    with (root / "pack.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, args.workers)
