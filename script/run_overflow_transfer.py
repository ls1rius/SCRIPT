"""External source RGB replay of the frozen TwinPast overflow policy."""

import argparse
import hashlib
import shutil
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import zip_longest
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_nlq_overlap import DATA
from script.run_online_pilot import read, reader, write
from script_core.early_memory import demand, spread
from script_core.live_index import HEADER, tape
from script_core.long_memory import encode, load
from script_core.overflow_codec import RescueBank, restore
from script_core.twin_pool import BUDGET, COUNT
from script_core.twin_pool import HEADER as PH

DESIGN = "27ed3f67277890a421da6a234a88cb7705e2c411f02b6ccf0e1a839f64a9e9d4"


def spec(root):
    assert reader.sha(root / "design.json") == DESIGN
    s = read(root / "design.json")
    for name, digest in s["files"].items():
        assert reader.sha(ROOT / "script_core" / (name + ".py")) == digest
    hist = ROOT / s["history"]
    assert (
        reader.sha(hist / "members.json") == s["members_sha"]
        and reader.sha(hist / "archives.json") == s["archives_sha"]
    )
    groups = {"ego": {}}
    for k in s["batches"]:
        groups[k] = {}
    members = read(hist / "members.json")
    lookup = {u: k for k in s["batches"] for u in members[k]}
    for name, sha in s["captures"].items():
        base = ROOT / "workdirs" / name
        assert reader.sha(base / "captures.json") == sha
        for r in read(base / "captures.json"):
            key = r["key"]
            tag = "ego" if "source" in r else lookup[key]
            assert key not in groups[tag]
            groups[tag][key] = (base, r)
    assert len(groups["ego"]) == 101 and len(lookup) == 40
    for k in s["batches"]:
        assert set(groups[k]) == set(members[k])
    return hist, groups


def digest(x):
    return hashlib.sha256(x).hexdigest()


def probe(bank, refs):
    copied = RescueBank()
    copied.data[:] = bank.data
    seq = copied.readout()
    assert [i for i, _, _, _ in seq] == spread(bank.n, 16)[:8]
    err = []
    for i, t, code, img in seq:
        ts, x, _ = refs[i]
        assert t == ts
        value = int(cv2.norm(img, x, cv2.NORM_L1))
        assert not value or code < 0
        err.append(value)
    return {
        "n": copied.n,
        "ordinals": [v[0] for v in seq],
        "errors": err,
        "sha": digest(np.stack([v[3] for v in seq])),
    }


def stream_replay(stream):
    bank = RescueBank()
    refs = {}
    previous = {}
    events = []
    probes = []
    admitted = peak = raw_peak = over = 0
    for n, (stamp, img) in enumerate(stream, 1):
        target = set(demand(n))
        used, ev, size = bank.arrive(stamp, img)
        assert used <= BUDGET and len(bank.data) == BUDGET and bank.n == n
        events.extend((n, *e) for e in ev)
        refs = {i: v for i, v in refs.items() if i in target}
        if size:
            refs[n - 1] = (stamp, img.copy(), size)
            admitted += 1
        assert set(refs) == target
        raw = COUNT.size + sum(PH.size + v[2] for v in refs.values())
        raw_peak = max(raw_peak, raw)
        over += int(raw > BUDGET)
        peak = max(peak, used)
        live = bank.entries()
        assert used == COUNT.size + sum(PH.size + abs(code) for i, t, code, b in live)
        assert [v[0] for v in live] == sorted(target)
        for i, t, code, b in live:
            assert t == refs[i][0]
            if code > 0 and previous.get(i) != b:
                assert np.array_equal(restore(code, b), refs[i][1])
        previous = {i: b for i, _, _, b in live}
        if n >= 16 and n & (n - 1) == 0:
            probes.append(probe(bank, refs))
    assert bank.n >= 16
    if probes[-1]["n"] != bank.n:
        probes.append(probe(bank, refs))
    assert bool(events) == (raw_peak > BUDGET)
    final = probes[-1]
    return {
        "n": bank.n,
        "admitted": admitted,
        "peak": peak,
        "raw_peak": raw_peak,
        "over": over,
        "events": events,
        "webp": sum(0 < z < old for _, _, old, z in events),
        "yuv": sum(z < 0 for _, _, _, z in events),
        "changed": sum(v > 0 for v in final["errors"]),
        "probes": probes,
        "times": [refs[i][0] for i in final["ordinals"]],
        "ref_sha": digest(np.stack([refs[i][1] for i in final["ordinals"]])),
    }


def samples(path, ego):
    with av.open(str(path)) as video:
        track = video.streams.video[0]
        track.thread_count = 2 if ego else 4
        if not ego:
            track.thread_type = "AUTO"
        target = 0
        for i, frame in enumerate(video.decode(track)):
            if i == 0:
                start = frame.time
            if ego:
                assert abs(float(frame.time) - i / 30) < 1e-4
                if i % 10:
                    continue
                stamp = i / 30
            else:
                stamp = frame.time - start
                if stamp < target:
                    continue
                assert int(stamp) == target
            yield stamp, frame, target
            target += 1
        if ego:
            assert i == 5399 and target == 540


def source(path, record, base, ego):
    f = base / (record["key"] + ".tape")
    assert reader.sha(f) == record["sha"]
    with f.open("rb") as src:
        for row, b in zip_longest(samples(path, ego), tape(src)):
            assert row is not None and b
            t, frame, i = row
            ms = i * 1000 if ego else round(t * 1000)
            assert ms == HEADER.unpack_from(b)[0]
            img = None
            if i in demand(i + 1):
                original = frame.reformat(
                    width=336, height=196, format="rgb24"
                ).to_image()
                payload = encode(original, ms)
                assert payload[: len(b)] == b and len(b) == 8 + HEADER.unpack_from(b)[1]
                img = np.asarray(original)
            yield t, img


def check_raw(history, key, result):
    d = history / "states" / key
    meta = read(d / "metadata.json")
    assert reader.sha(d / "raw.bin") == meta["hashes"]["raw.bin"]
    n, t, x = load(d / "raw.bin", False)
    assert n == meta["samples"] == result["n"]
    assert t[:8] == [round(v * 1000) / 1000 for v in result["times"]]
    assert result["ref_sha"] == digest(np.stack([np.asarray(v) for v in x[:8]]))


def one(job):
    root, hist, tag, base, r, name = job
    cv2.setNumThreads(1)
    k = r["key"]
    dest = root / tag / (k + ".json")
    if dest.exists():
        z = read(dest)
        assert z["design"] == DESIGN and z["sha"] == r["sha"] and z["n"] == r["n"]
        return z
    start = time.monotonic()
    if tag == "ego":
        path = DATA / "videos" / (k + ".mp4")
        assert reader.sha(path) == r["source"]
        result = stream_replay(source(path, r, base, True))
    else:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "video.mp4"
            with (
                zipfile.ZipFile(root / "archives" / (tag + ".zip.part")) as archive,
                archive.open(name) as src,
                path.open("xb") as out,
            ):
                shutil.copyfileobj(src, out, 2**20)
            result = stream_replay(source(path, r, base, False))
            check_raw(hist, k, result)
    assert result["n"] == r["n"]
    result.update(
        key=k, sha=r["sha"], tag=tag, design=DESIGN, elapsed=time.monotonic() - start
    )
    write(dest, result)
    return result


def run(root, tag, workers):
    hist, groups = spec(root)
    (root / tag).mkdir(exist_ok=True)
    paths = {}
    if tag != "ego":
        archive = root / "archives" / (tag + ".zip.part")
        expected = read(hist / "archives.json")[tag]
        assert read(root / "archives" / (tag + ".ready")) == expected
        assert reader.sha(archive) == expected["sha256"]
        with zipfile.ZipFile(archive) as z:
            paths = {Path(n).stem: n for n in z.namelist() if n.endswith(".mp4")}
        assert set(paths) == set(groups[tag])
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        pending = [
            pool.submit(one, (root, hist, tag, base, r, paths.get(k)))
            for k, (base, r) in groups[tag].items()
        ]
        for fut in as_completed(pending):
            v = fut.result()
            rows.append(v)
            print(
                len(rows),
                v["key"],
                v["n"],
                v["raw_peak"],
                v["peak"],
                v["webp"],
                v["yuv"],
                v["changed"],
                flush=True,
            )
            write(
                root / (tag + "_progress.json"),
                {
                    "at": reader.now(),
                    "completed": len(rows),
                    "planned": len(pending),
                    "arrivals": sum(r["n"] for r in rows),
                },
            )
    write(
        root / (tag + "_done.json"),
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "keys": sorted(x["key"] for x in rows),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    run(a.out.resolve(), a.group, a.workers)
