"""Isolate added storage at the original image fidelity using an explicit 2 MiB control."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_double_grid import DoubleGrid, Key8, freeze, read, reader, work, write
from script.run_double_grid import HEADER, spread, tape
from script_core.packet_key8 import ROOM, SMALL
from script_core.reserved_index import fit

DESIGN = "b6922ad71b5e4f3d69660e9efd3e20845e698224fb7ac221258e9b4bf5f43951"
ENTRY = "script/read_grid_quality.py"


class Wide:
    @classmethod
    def restore(cls, data):
        obj = cls()
        cut = 4 + 192 * SMALL
        obj.first = Key8.restore(data[:cut])
        obj.second = Key8.restore(data[:4] + data[cut:])
        assert obj.first.n == obj.second.n >= 384
        assert [int(t) for t in obj.times()] == spread(obj.first.n, 384)
        return obj

    def times(self):
        return self.first.times() + self.second.times()

    def image(self, i):
        return self.first.image(i) if i < 192 else self.second.image(i - 192)


def build(args):
    dest, g, k, case, source = args
    f = g / "shards/s0"
    small = DoubleGrid.restore((f / (k + ".bin")).read_bytes())
    keys = small.matrix()
    original = Path(source) / (k + ".key8")
    assert reader.sha(original) == case["old"]
    old = original.read_bytes()
    path = Path(case["path"])
    assert reader.sha(path) == case["sha"]
    idx = set(spread(small.n, 384))
    stamps = small.times()
    data = bytearray(old[:4])
    j = 0
    with path.open("rb") as handle:
        for i, p in enumerate(tape(handle)):
            if i in idx:
                assert HEADER.unpack_from(p)[0] / 1000 == stamps[j]
                data.extend(fit(p, ROOM).ljust(ROOM, b"\0"))
                data.extend(keys[j].tobytes())
                j += 1
    assert i + 1 == small.n and j == 384 and len(data) == 2097028
    wide = Wide.restore(data)
    assert wide.times() == stamps
    assert np.array_equal(np.vstack([wide.first.matrix(), wide.second.matrix()]), keys)
    sub = read(f / (k + ".build.json"))["sub"]
    assert b"".join(data[4 + i * SMALL : 4 + (i + 1) * SMALL] for i in sub) == old[4:]
    dest.write_bytes(data)
    return k, reader.sha(dest)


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
                q["selections"] = {"high384": q["selections"]["low384"]}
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
        work(root, Wide, ("high384",))
