"""Fresh one-Hz streams outside the 40 previously replayed LVBench videos."""

import argparse
import hashlib
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_recent_video import (
    COUNT_FIELD,
    HEADER,
    HEIGHT,
    WIDTH,
    encode,
    read,
    reader,
    tape,
    write,
)
from script.run_prefix_delay import eligible, spread
from script_core.clock_query import target
from script_core.long_memory import SLOT
from script_core.packet_key8 import Key8
from script_core.packet_stream import COUNTER

DESIGN = "fb21bafc508033f98b2e1ff61fad5eadf369dd94e4a61995f27e703b668cb70d"
CHUNKS = ("012", "009", "013", "008", "006", "005", "003", "004")
PHASES = (("R0", 0), ("R32", 32), ("R568", 568))


def jitter(uid):
    return hashlib.sha256(f"lv-jitter-1213/{uid}".encode()).digest()[0] % 32


def cohort(series, source, pilot, replica):
    for p in (source, pilot, replica):
        reader.clean.verify(p)
    archive = Path(read(source / "protocol.json")["key8"])
    queries = read(source / "queries.json")
    gold = {}
    prompts = {}
    for part in sorted(archive.glob("part-*")):
        reader.clean.verify(part)
        gold.update(read(Path(read(part / "protocol.json")["old"]) / "evaluation.json"))
        prompts.update(read(part / "queries.json"))
    excluded = set(read(pilot / "cases.json")) | set(read(replica / "cases.json"))
    keys = set(queries) - excluded
    assert len(keys) == 43 and len(excluded) == 40
    groups = {part: {} for part in CHUNKS}
    for key in sorted(keys):
        meta = read(series / "states" / key / "metadata.json")
        n = meta["samples"]
        assert n == Key8.restore((source / "data" / (key + ".key8")).read_bytes()).n
        asks = {}
        for uid, stem in queries[key].items():
            g = gold[uid]
            assert g["video"] == key and prompts[key][uid]["query"] == stem
            if eligible(g["bounds"], n) and target(stem) is None:
                start = int(g["bounds"][1]) + jitter(uid)
                assert 192 <= start and start + 568 < n
                asks[uid] = {"start": start, "stem": stem}
        groups[meta["archive"]][key] = {"asks": asks, "n": n}
    cases = [c for v in groups.values() for c in v.values()]
    uids = [u for c in cases for u in c["asks"]]
    assert len(set(uids)) == len(uids) == 281 and sum(c["n"] for c in cases) == 198004
    assert sum(bool(c["asks"]) for c in cases) == 42
    return groups, prompts, gold


def validate(path, n, ref):
    # Independent stream walk against all original 192 fixed history packets.
    sites = set(spread(n, 192))
    pieces = []
    with path.open("rb") as stream:
        for i, packet in enumerate(tape(stream)):
            assert HEADER.unpack_from(packet)[0] // 1000 == i
            if i in sites:
                pieces.append(packet.ljust(SLOT, b"\0"))
    assert i + 1 == n and len(pieces) == 192
    assert COUNTER.pack(n) + b"".join(pieces) == ref.read_bytes()


def one(job):
    root, series, chunk, k, name, n = job
    ref = series / "states" / k / "compressed.bin"
    meta = read(ref.parent / "metadata.json")
    assert reader.sha(ref) == meta["hashes"]["compressed.bin"]
    f = root / (k + ".tape")
    done = root / (k + ".capture.json")
    if done.exists():
        r = read(done)
        assert (
            r["sha"] == reader.sha(f)
            and r["n"] == n
            and r["reference"] == reader.sha(ref)
        )
        validate(f, n, ref)
        return r
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        raw = Path(tmp) / "movie.mp4"
        with (
            zipfile.ZipFile(root / (chunk + ".zip.part")) as z,
            z.open(name) as src,
            raw.open("xb") as dst,
        ):
            shutil.copyfileobj(src, dst, 2**20)
        dense = Path(tmp) / "stream"
        with av.open(str(raw)) as video, dense.open("xb") as dst:
            track = video.streams.video[0]
            track.thread_count = 4
            track.thread_type = "AUTO"
            start = None
            j = 0
            for frame in video.decode(track):
                if start is None:
                    start = frame.time
                t = frame.time - start
                if t < j:
                    continue
                assert int(t) == j
                if j % 300 == 0:
                    if (root / "STOP").exists():
                        raise RuntimeError("stopped")
                    write(
                        root / (k + ".progress.json"),
                        {"at": reader.now(), "j": j, "n": n},
                    )
                packet = encode(
                    frame.reformat(
                        width=WIDTH, height=HEIGHT, format="rgb24"
                    ).to_image(),
                    round(t * 1000),
                )
                size = 8 + HEADER.unpack_from(packet)[1]
                dst.write(COUNT_FIELD.pack(size))
                dst.write(packet[:size])
                j += 1
        assert j == n
        validate(dense, n, ref)
        if f.exists():
            assert reader.sha(dense) == reader.sha(f)
        else:
            dense.rename(f)
    row = {
        "at": reader.now(),
        "key": k,
        "n": n,
        "sha": reader.sha(f),
        "reference": reader.sha(ref),
        "part": chunk,
    }
    write(done, row)
    print(row, flush=True)
    return row


def run(root, paths):
    assert reader.sha(root / "design.json") == DESIGN
    groups, _, _ = cohort(**paths)
    series = paths["series"]
    write(root / "sources.json", {k: str(v) for k, v in paths.items()})
    write(root / "cases.json", groups)
    print(
        "offsets",
        Counter(
            jitter(u) // 8
            for vs in groups.values()
            for c in vs.values()
            for u in c["asks"]
        ),
        flush=True,
    )
    allrows = []
    for part, cases in groups.items():
        dst = root / part
        dst.mkdir(exist_ok=True)
        manifest = dst / "captures.json"
        if manifest.exists():
            rows = read(manifest)
            assert {r["key"] for r in rows} == set(cases)
            assert all(
                reader.sha(root / (r["key"] + ".tape")) == r["sha"] for r in rows
            )
            allrows.extend(rows)
            continue
        begin = time.monotonic()
        while not (root / (part + ".ready")).exists():
            if (root / "STOP").exists() or time.monotonic() - begin > 7200:
                raise RuntimeError("source unavailable")
            time.sleep(5)
        archive = root / (part + ".zip.part")
        assert reader.sha(archive) == read(series / "archives.json")[part]["sha256"]
        with zipfile.ZipFile(archive) as z:
            files = {Path(f).stem: f for f in z.namelist() if f.endswith(".mp4")}
            assert set(cases) <= set(files)
            assert (
                shutil.disk_usage(root).free
                > sum(z.getinfo(files[k]).file_size for k in cases) + 10 * 2**30
            )
        with ProcessPoolExecutor(3) as pool:
            rows = list(
                pool.map(
                    one,
                    [
                        (root, series, part, k, files[k], v["n"])
                        for k, v in cases.items()
                    ],
                )
            )
        assert len(rows) == len(cases)
        write(manifest, rows)
        allrows.extend(rows)
        archive.unlink()
    assert len(allrows) == 43 and sum(r["n"] for r in allrows) == 198004
    write(root / "captures.json", allrows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("out", "series", "source", "pilot", "replica"):
        parser.add_argument("--" + k, type=Path, required=True)
    params = vars(parser.parse_args())
    run(params.pop("out").resolve(), {k: v.resolve() for k, v in params.items()})
