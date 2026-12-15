"""Reacquire fully sampled packets and compare with a previous sparse stream."""

import argparse
import shutil
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_live_index import HEIGHT, WIDTH, encode, read, reader, write
from script_core.delay_protocol import REPLICA, profile
from script_core.live_index import COUNT_FIELD, tape
from script_core.sealed_index import HEADER

DESIGN = "6047200a7008fd4407d2ef0d32461d0825faabcf079200ab6220f4ea2ad49ece"


def check(dense, old):
    verified = 0
    with dense.open("rb") as f, old.open("rb") as g:
        for j, (buf, anchor) in enumerate(
            zip_longest(tape(f), tape(g), fillvalue=False)
        ):
            assert (
                buf and anchor is not False and HEADER.unpack_from(buf)[0] // 1000 == j
            )
            if anchor is not None:
                assert anchor == buf
                verified += 1
    return j + 1, verified


def one(job):
    root, base, name, rec = job
    k = rec["key"]
    sparse = base / (k + ".tape")
    assert reader.sha(sparse) == rec["sha"]
    dest = root / (k + ".tape")
    meta = root / (k + ".capture.json")
    if meta.exists():
        result = read(meta)
        assert reader.sha(dest) == result["sha"] and check(dest, sparse) == (
            rec["n"],
            rec["accepted"],
        )
        return result
    with (
        tempfile.TemporaryDirectory(dir=root) as tmp,
        zipfile.ZipFile(root / (rec["batch"] + ".zip.part")) as archive,
    ):
        raw = Path(tmp) / "input.mp4"
        with archive.open(name) as src, raw.open("xb") as output:
            shutil.copyfileobj(src, output, 2**20)
        dense = Path(tmp) / "packets"
        with av.open(str(raw)) as video, dense.open("xb") as f:
            track = video.streams.video[0]
            track.thread_count = 4
            track.thread_type = "AUTO"
            start = None
            target = 0
            for frame in video.decode(track):
                if start is None:
                    start = frame.time
                t = frame.time - start
                if t < target:
                    continue
                if target % 300 == 0:
                    if (root / "STOP").exists():
                        raise RuntimeError("stopped")
                    write(
                        root / (k + ".progress.json"),
                        {"at": reader.now(), "arrivals": target},
                    )
                assert int(t) == target
                packet = encode(
                    frame.reformat(
                        width=WIDTH, height=HEIGHT, format="rgb24"
                    ).to_image(),
                    round(t * 1000),
                )
                size = 8 + HEADER.unpack_from(packet)[1]
                f.write(COUNT_FIELD.pack(size))
                f.write(packet[:size])
                target += 1
        n, verified = check(dense, sparse)
        assert (n, verified) == (rec["n"], rec["accepted"]) and not dest.exists()
        dense.rename(dest)
    result = {
        "at": reader.now(),
        "key": k,
        "n": n,
        "verified": verified,
        "sha": reader.sha(dest),
    }
    write(meta, result)
    print(result, flush=True)
    return result


def capture(root, base, series):
    assert reader.sha(root / "design.json") == DESIGN and profile(base) == REPLICA
    assert read(base / "summary.json")["exact"]
    archive = root / "011.zip.part"
    assert (root / "011.ready").is_file() and reader.sha(archive) == read(
        series / "archives.json"
    )["011"]["sha256"]
    assert shutil.disk_usage(root).free > 18 * 2**30
    with zipfile.ZipFile(archive) as z:
        files = {
            Path(x.filename).stem: x.filename
            for x in z.infolist()
            if x.filename.endswith(".mp4")
        }
    refs = [r for r in read(base / "captures.json") if r["batch"] == "011"]
    assert set(files) == {r["key"] for r in refs} and len(refs) == 12
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(one, [(root, base, files[r["key"]], r) for r in refs]))
    assert sum(r["n"] for r in rows) == 54198
    write(root / "captures.json", rows)
    archive.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("out", "base", "series"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    capture(a.out.resolve(), a.base.resolve(), a.series.resolve())
