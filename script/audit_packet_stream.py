"""Verify final transcoding against streaming, including intermediate restores."""

import argparse
import hashlib
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_capacity_curve import read, reader, write
from script_core.equal_bytes import LIMIT, transcode
from script_core.live_index import tape
from script_core.long_memory import COUNT, SLOT
from script_core.online_retention import spread
from script_core.packet_stream import COUNTER, PacketStream
from script_core.reserved_index import fit


def audit(live, out):
    reader.clean.verify(live)
    results = {}
    for rec in read(live / "protocol.json")["captures"]:
        key = rec["key"]
        source = live / "tapes" / key
        fixed = live / "fixed" / key
        assert reader.sha(source) == rec["sha"] and reader.sha(fixed) == rec["fixed"]
        states = {k: PacketStream(k) for k in (64, 192)}
        timers = {k: 0.0 for k in states}
        accepted = {k: 0 for k in states}
        # Offline verifier only. Neither tested writer is passed this reference.
        raw = {}
        checkpoints = []
        with source.open("rb") as f:
            for n, packet in enumerate(tape(f), 1):
                if packet is not None:
                    raw[n - 1] = packet
                for k, x in states.items():
                    start = time.perf_counter()
                    taken = x.push(packet)
                    timers[k] += time.perf_counter() - start
                    assert taken == ((n - 1) in spread(n, k))
                    assert x.n == n and len(x.storage) <= LIMIT
                    if k == COUNT:
                        assert taken == (packet is not None)
                    accepted[k] += int(taken)
                if n in (1, 63, 64, 65, 191, 192, 193, rec["n"]) or n % 300 == 0:
                    for k, x in states.items():
                        # A restart must require just the image bytes and count.
                        z = PacketStream.restore(bytes(x.storage), k)
                        size = (LIMIT - 4) // k
                        positions = spread(n, k)
                        assert z.n == n
                        for j, i in enumerate(positions):
                            if k == 64 or n in (193, rec["n"]):
                                assert z.storage[
                                    4 + j * size : 4 + (j + 1) * size
                                ] == fit(raw[i], size).ljust(size, b"\0")
                            else:
                                assert (
                                    z.storage[4 + j * size : 8 + j * size] == raw[i][:4]
                                )
                        states[k] = z
                    checkpoints.append(n)
        assert n == rec["n"] and accepted[192] == rec["accepted"]
        with tempfile.TemporaryDirectory() as d:
            compact = Path(d) / "small"
            lengths = transcode(fixed, compact)
            assert states[192].storage == compact.read_bytes()
            slots = spread(n, 192)
            data = fixed.read_bytes()
            subset = [slots.index(i) for i in spread(n, 64)]
            assert states[64].storage == COUNTER.pack(n) + b"".join(
                data[4 + i * SLOT : 4 + (i + 1) * SLOT] for i in subset
            )
        results[key] = {
            "n": n,
            "checkpoints": checkpoints,
            "accepted": accepted,
            "seconds": timers,
            "recompressed_at_end": sum(a != b for a, b in lengths),
            "size": {k: len(x.storage) for k, x in states.items()},
            "sha": {
                k: hashlib.sha256(x.storage).hexdigest() for k, x in states.items()
            },
        }
    assert len(results) == 2
    write(out, {"at": reader.now(), "complete": True, "results": results})
    for key, v in results.items():
        print(key, len(v["checkpoints"]), v["accepted"], v["seconds"], v["size"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    audit(a.live.resolve(), a.out)
