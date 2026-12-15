"""Collect exact payload sizes for reproducible counterfactual encoding schedules."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_recent_video import DESIGN, HEADER, read, reader, tape, write
from script_core.packet_key8 import DIM, ROOM
from script_core.reserved_index import fit


def measure(job):
    base, out, key = job
    packet_file = base / (key + ".tape")
    rec = read(base / (key + ".capture.json"))
    assert reader.sha(packet_file) == rec["sha"]
    dest = out / (key + ".json")
    if dest.exists():
        result = read(dest)
        assert result["source"] == rec["sha"] and len(result["sizes"]) == rec["n"]
        return
    sizes = []
    with packet_file.open("rb") as f:
        for j, packet in enumerate(tape(f)):
            assert HEADER.unpack_from(packet)[0] // 1000 == j
            sizes.append([len(packet), len(fit(packet, ROOM)) + DIM])
    assert len(sizes) == rec["n"]
    write(dest, {"at": reader.now(), "source": rec["sha"], "sizes": sizes})
    print(key, len(sizes), flush=True)


def run(base, out, *, design=DESIGN, expected=12, timeout=1800):
    assert reader.sha(base / "design.json") == design
    start = time.monotonic()
    seen = set()
    with ProcessPoolExecutor(3) as pool:
        futures = []
        while True:
            for path in sorted(base.glob("*.capture.json")):
                key = path.name.removesuffix(".capture.json")
                if key not in seen:
                    futures.append(pool.submit(measure, (base, out, key)))
                    seen.add(key)
            assert len(seen) <= expected
            if len(seen) == expected:
                break
            if (
                (out / "STOP").exists()
                or (base / "STOP").exists()
                or time.monotonic() - start > timeout
            ):
                raise RuntimeError("missing captures")
            time.sleep(5)
        for future in futures:
            future.result()
    write(
        out / "lengths.json", {k: reader.sha(out / (k + ".json")) for k in sorted(seen)}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.base.resolve(), a.out.resolve())
