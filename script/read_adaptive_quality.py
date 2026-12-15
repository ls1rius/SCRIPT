"""Evaluate 3 distinct serialized banks at identical retrieval positions."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_double_grid import freeze, inputs, work
from script.replay_quality import ARMS, CLASSES, DESIGN, read, reader, write

ENTRY = "script/read_adaptive_quality.py"


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    rec = read(root / "replay.json")
    assert rec["complete"]
    checked = inputs(src)
    for i in range(4):
        ref = src / f"qa-{i}"
        reader.clean.verify(ref)
        out = root / ref.name
        out.mkdir()
        for a in ARMS:
            (out / a).mkdir()
        qs = read(ref / "queries.json")
        for k, items in qs.items():
            assert checked[k][2] == items
            for a in ARMS:
                assert reader.sha(root / a / k) == rec["records"][k]["hashes"][a]
                (out / a / k).symlink_to(root / a / k)
            for q in items.values():
                q["selections"] = {a: q["selections"]["low192"] for a in ARMS}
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
        work(root, arms=ARMS, alternatives=CLASSES)
