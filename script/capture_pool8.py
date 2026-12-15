"""Re-decode selected archive members and certify the exact fixed end packets."""

import argparse
import shutil
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_live_index import capture, read, reader, write
from script_core.delay_protocol import profile
from script_core.live_index import tape
from script_core.long_memory import COUNT, SLOT
from script_core.online_retention import spread
from script_core.packet_stream import COUNTER


def check(path, fixed):
    keep = {}
    accepted = 0
    with path.open("rb") as stream:
        for n, buf in enumerate(tape(stream), 1):
            sites = spread(n, COUNT)
            assert (n - 1 in sites) == (buf is not None)
            if buf is not None:
                accepted += 1
                for j in keep.keys() - set(sites):
                    del keep[j]
                keep[n - 1] = buf
    assert list(keep) == sites and len(keep) == COUNT
    assert (
        COUNTER.pack(n) + b"".join(p.ljust(SLOT, b"\0") for p in keep.values())
        == fixed.read_bytes()
    )
    return n, accepted


def one(job):
    study, series, batch, key, name = job
    if (study / "STOP").exists():
        raise RuntimeError("stopped")
    f = study / (key + ".tape")
    meta = read(series / "states" / key / "metadata.json")
    fixed = series / "states" / key / "compressed.bin"
    assert (
        reader.sha(fixed) == meta["hashes"]["compressed.bin"]
        and meta["archive"] == batch
    )
    saved = study / (key + ".capture.json")
    if saved.exists():
        rec = read(saved)
        assert reader.sha(f) == rec["sha"] and reader.sha(fixed) == rec["fixed"]
        assert check(f, fixed) == (rec["n"], rec["accepted"])
        return rec
    with (
        zipfile.ZipFile(study / (batch + ".zip.part")) as archive,
        tempfile.TemporaryDirectory(dir=study) as tmp,
    ):
        movie = Path(tmp) / "src.mp4"
        with archive.open(name) as source, movie.open("xb") as output:
            shutil.copyfileobj(source, output, 2**20)
        # Progress and STOP must refer to the study directory.
        temp = study / (key + ".partial." + Path(tmp).name)
        n, accepted = capture(movie, temp, key)
        assert n == meta["samples"] and check(temp, fixed) == (n, accepted)
        assert not f.exists()
        temp.rename(f)
    rec = {
        "at": reader.now(),
        "key": key,
        "batch": batch,
        "n": n,
        "accepted": accepted,
        "fixed": reader.sha(fixed),
        "sha": reader.sha(f),
    }
    write(saved, rec)
    print(rec, flush=True)
    return rec


def run(study, series):
    spec = profile(study, "capture")
    archives = read(series / "archives.json")
    members = read(series / "members.json")
    rows = []
    for batch, _ in spec.chunks:
        manifest = study / (batch + ".captures.json")
        if manifest.exists():
            rows.extend(read(manifest))
            continue
        archive = study / (batch + ".zip.part")
        t = time.monotonic()
        while not (study / (batch + ".ready")).is_file():
            if (study / "STOP").exists() or time.monotonic() - t > 7200:
                raise RuntimeError("missing verified archive")
            time.sleep(5)
        assert reader.sha(archive) == archives[batch]["sha256"]
        with zipfile.ZipFile(archive) as z:
            files = {
                Path(i.filename).stem: i.filename
                for i in z.infolist()
                if i.filename.endswith(".mp4")
            }
            assert set(files) == set(members[batch])
            assert (
                shutil.disk_usage(study).free
                > sum(z.getinfo(v).file_size for v in files.values()) + 10 * 2**30
            )
        jobs = [(study, series, batch, k, files[k]) for k in members[batch]]
        with ProcessPoolExecutor(3) as pool:
            group = list(pool.map(one, jobs))
        write(manifest, group)
        rows.extend(group)
        # Only this run's verified temporary download, after all member checks.
        archive.unlink()
    assert len(rows) == len({r["key"] for r in rows}) == spec.videos
    write(study / "captures.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--series", type=Path, required=True)
    a = p.parse_args()
    run(a.study.resolve(), a.series.resolve())
