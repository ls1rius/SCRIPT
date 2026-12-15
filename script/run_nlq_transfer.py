"""Replay verified EgoSchema source clips for an external NLQ interval diagnostic."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_nlq_overlap import DATA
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
from script.run_deferred_transfer import CAPS, POLICY, freeze, work

DESIGN = "80089cf99e3f6e535b55b60d0bfe1602a3451fe190dc048193f5b8ca3db6fd6e"
ENTRY = "script/run_nlq_transfer.py"
PHASE = (("end", 0),)


def cohort(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    base = ROOT / plan["input"]
    aliases = read(base / "aliases.json")
    items = read(base / "matches.json")["val"]
    cases = {}
    for r in items:
        assert 0 <= r["lo"] < r["hi"] <= 180 and r["query"].strip()
        tasks = cases.setdefault(r["clip"], {"n": 540, "asks": {}})["asks"]
        tasks[r["id"]] = {"start": 540, "stem": r["query"]}
    assert len(cases) == 101 and len(items) == len({x["id"] for x in items}) == 444
    assert len({r["video"] for r in items}) == 60
    return cases, items, aliases["sha256"], plan


def capture(args):
    root, k, digest = args
    f = DATA / "videos" / f"{k}.mp4"
    assert reader.sha(f) == digest
    dest = root / (k + ".tape")
    tmp = dest.with_suffix(".tmp")
    meta = dest.with_suffix(".capture.json")
    if meta.exists():
        r = read(meta)
        assert r["sha"] == reader.sha(dest) and r["source"] == digest
        return r
    count = 0
    with av.open(str(f)) as video, tmp.open("wb") as stream:
        track = video.streams.video[0]
        track.thread_count = 2
        for i, frame in enumerate(video.decode(track)):
            assert abs(float(frame.time) - i / 30) < 1e-4
            if i % 10:
                continue
            rgb = frame.reformat(width=WIDTH, height=HEIGHT, format="rgb24").to_image()
            buf = encode(rgb, 1000 * count)
            n = 8 + HEADER.unpack_from(buf)[1]
            stream.write(COUNT_FIELD.pack(n))
            stream.write(buf[:n])
            count += 1
    assert i == 5399 and count == 540
    with tmp.open("rb") as f:
        assert [HEADER.unpack_from(v)[0] for v in tape(f)] == list(
            range(0, 540000, 1000)
        )
    tmp.replace(dest)
    r = {
        "key": k,
        "n": count,
        "sha": reader.sha(dest),
        "source": digest,
        "frames": 5400,
        "bytes": dest.stat().st_size,
    }
    write(meta, r)
    return r


def prepare(root):
    cases, _, hashes, plan = cohort(root)
    rows = []
    with ProcessPoolExecutor(5) as pool:
        for row in pool.map(capture, [(root, k, hashes[k]) for k in sorted(cases)]):
            rows.append(row)
            write(
                root / "progress.json",
                {"at": reader.now(), "clips": len(rows), "total": len(cases)},
            )
    write(root / "captures.json", rows)
    for w in (8, 32):
        out = root / f"gpu-{w}"
        (out / "tapes").mkdir(parents=True)
        for k in cases:
            (out / "tapes" / k).symlink_to(root / (k + ".tape"))
        write(out / "cases.json", cases)
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "clip": plan["clip"],
                "reserve": w,
                "cap": CAPS[w],
                "policy": POLICY[w],
                "rate": 3,
                "phases": dict(PHASE),
            },
        )
        freeze(out, design=DESIGN)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    else:
        work(root, PHASE)
