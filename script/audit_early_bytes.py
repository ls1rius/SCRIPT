"""Sequential read of every stored RGB stream, independent fixed-size banks."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write
from script_core.early_memory import advance, demand, spread
from script_core.image_slots import Slots

CAP = {"first8": 14, "demand8": 8, "spread8": 8}
SIZE = 196 * 336 * 3


def stream(path, times):
    banks = {k: Slots(v, SIZE) for k, v in CAP.items()}
    rgb = bytearray(SIZE)
    with path.open("rb") as f:
        version = np.lib.format.read_magic(f)
        header = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }[version]
        shape, fortran, dtype = header(f)
        assert shape[1:] == (196, 336, 3) and not fortran and dtype == np.uint8
        for i, t in enumerate(times):
            if f.readinto(rgb) != SIZE:
                raise ValueError("truncated RGB stream")
            n = i + 1
            old = [j for j, _, _ in banks["demand8"].entries()]
            banks["demand8"].push(t, rgb, advance(old, n))
            banks["first8"].push(t, rgb, demand(n))
            banks["spread8"].push(t, rgb, spread(n, 8))
        assert not f.read(1) and len(times) == shape[0]
    return banks


def run(root):
    count, total = 0, 0
    digests = {k: hashlib.sha256() for k in CAP}
    for part in ["dev", "replica"]:
        d = root / part
        cases = read(d / "cases.json")
        for uid, c in cases.items():
            path = d / "frames" / f"{uid}.npy"
            banks = stream(path, c["times"])
            # Read-only scoring reference opened after every slot update has finished.
            ref = np.load(path, mmap_mode="r", allow_pickle=False)
            for k, bank in banks.items():
                slots = {i: (t, pix) for i, t, pix in bank.entries()}
                choice = spread(bank.count, 16)[:8] if k == "first8" else sorted(slots)
                assert choice == c["arms"][k] == c["clock"][k] and len(choice) == 8
                for i in choice:
                    t, pix = slots[i]
                    assert t == c["times"][i] and np.array_equal(
                        np.frombuffer(pix, dtype=np.uint8), ref[i].reshape(-1)
                    )
                    digests[k].update(pix)
            total += len(c["times"])
            count += 1
            if count % 50 == 0:
                print(count, total, flush=True)
    assert count == 418
    data = {
        "at": reader.now(),
        "branches": count,
        "arrivals": total,
        "read_frames_per_arm": count * 8,
        "slot_bytes": {k: len(b.data) for k, b in banks.items()},
        "output_sha256": {k: h.hexdigest() for k, h in digests.items()},
    }
    write(root / "bytes.json", data)
    print(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
