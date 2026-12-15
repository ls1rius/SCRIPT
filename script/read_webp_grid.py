"""Fixed-byte WebP diagnostic with the exact two grids and archived 8-bit keys."""

import argparse
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_double_grid import DoubleGrid, freeze, read, reader, work, write
from script.run_double_grid import HEADER, spread, tape
from script_core.webp_grid import WebGrid, decode, make, payload

DESIGN = "099fe6219408edd6b0775102e3692ecf4d0868c4635b5cf8a210cab78ed9d79a"
ENTRY = "script/read_webp_grid.py"


def build(args):
    dest, g, k, case, _source = args
    f = g / "shards/s0"
    small = DoubleGrid.restore((f / (k + ".bin")).read_bytes())
    keys = small.matrix()
    path = Path(case["path"])
    assert reader.sha(path) == case["sha"]
    idx = set(spread(small.n, 384))
    shared = set(spread(small.n, 192))
    stamps = small.times()
    data = bytearray(small.storage[:4])
    j = 0
    seconds = 0.0
    lengths = []
    resized = 0
    refs = {}
    with path.open("rb") as handle:
        for i, p in enumerate(tape(handle)):
            if i in idx:
                stamp = HEADER.unpack_from(p)[0]
                assert stamp / 1000 == stamps[j]
                image = decode(p[8:])
                start = time.process_time()
                encoded = payload(image)
                seconds += time.process_time() - start
                data.extend(make(encoded, keys[j].tobytes(), stamp))
                with Image.open(io.BytesIO(encoded)) as im:
                    resized += int(im.size != image.size)
                if i in shared:
                    refs[j] = image
                    lengths.append(len(encoded))
                j += 1
    assert i + 1 == small.n and j == 384 and len(data) == 1048324
    bank = WebGrid.restore(data)
    assert bank.times() == stamps and np.array_equal(bank.matrix(), keys)
    errors = []
    for i in range(384):
        rgb = np.asarray(bank.image(i))
        assert rgb.shape == (196, 336, 3)
        if i in refs:
            errors.append(np.mean((rgb - np.asarray(refs[i], dtype=float)) ** 2))
    assert len(errors) == 192
    dest.write_bytes(data)
    return k, {
        "sha": reader.sha(dest),
        "mse": float(np.mean(errors)),
        "resized": resized,
        "mean_bytes": float(np.mean(lengths)),
        "cpu_seconds": seconds,
    }


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    assert read(src / "checked_localization.json")["complete"]
    (root / "banks").mkdir()
    jobs = []
    for g in sorted(src.glob("gpu-*")):
        reader.clean.verify(g)
        p = read(g / "protocol.json")
        jobs.extend(
            (root / "banks" / k, g, k, c, p["source"]) for k, c in p["cases"].items()
        )
    with ProcessPoolExecutor(8) as pool:
        hashes = {}
        for k, h in pool.map(build, jobs):
            hashes[k] = h
            write(
                root / "progress.json",
                {"at": reader.now(), "completed": len(hashes), "planned": 83},
            )
    assert len(hashes) == 83
    write(root / "hashes.json", hashes)
    for i in range(4):
        ref = src / f"qa-{i}"
        reader.clean.verify(ref)
        out = root / ref.name
        out.mkdir()
        (out / "banks").mkdir()
        qs = read(ref / "queries.json")
        for k, items in qs.items():
            (out / "banks" / k).symlink_to(root / "banks" / k)
            for q in items.values():
                q["selections"] = {
                    "web192": q["selections"]["low192"],
                    "web384": q["selections"]["low384"],
                }
        (out / "gate.bin").symlink_to((ref / "gate.bin").resolve())
        write(out / "gate.json", read(ref / "gate.json"))
        write(out / "queries.json", qs)
        write(
            out / "protocol.json",
            {**read(ref / "protocol.json"), "design": DESIGN, "at": reader.now()},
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
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    else:
        work(root, WebGrid, ("web192", "web384"))
