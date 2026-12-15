import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from script.capture_jitter import (
    COUNT_FIELD,
    COUNTER,
    DESIGN,
    HEADER,
    PHASES,
    encode,
    jitter,
    reader,
    spread,
    write,
)
from script.capture_jitter import validate as validate_source
from script.read_jitter import ARMS, CAPS, POLICY, validate
from script.report_jitter import effects
from script_core.pooled_key8 import DIM
from script_core.recent_defer import DeferredRecent


class TestJitter(unittest.TestCase):
    def test_assignment(self):
        self.assertEqual(
            [jitter(k) for k in ("000", "1", "42", "100")], [6, 28, 25, 22]
        )
        self.assertEqual({jitter(str(i)) for i in range(1000)}, set(range(32)))

    def test_interaction(self):
        rows = []
        for i in range(8):
            ok = {
                p + "_" + a: int(
                    (a == "W32" and p == "R0") or (a == "W8" and p == "R568")
                )
                for p, _ in PHASES
                for a in ARMS
            }
            rows.append(
                {
                    "key": str(i),
                    "offset": i * 4,
                    "answer": "A",
                    "ok": ok,
                    "credit": ok,
                    "prob": ok,
                    "ties": {k: [1 - v] for k, v in ok.items()},
                    "hits": ok,
                    "stored": ok,
                }
            )
        result = effects(rows)
        self.assertEqual(result["primary"]["net"], 16)
        self.assertTrue(result["supported"])
        self.assertEqual([v["n"] for v in result["offsets"].values()], [2, 2, 2, 2])

    def test_dry_replay(self):
        # An event ending at count 192, one packet per second. Assign every offset boundary.
        ids = {jitter(str(i)): str(i) for i in range(1000)}
        us = [ids[i] for i in (0, 7, 8, 31)]
        n = 800
        asks = {u: {"start": 192 + jitter(u), "stem": "q"} for u in us}
        prompts = {"v": {u: {"query": "q", "prompt": "prompt"} for u in us}}
        gold = {u: {"bounds": [191, 192], "video": "v"} for u in us}
        stops = {q["start"] + lag for q in asks.values() for _, lag in PHASES} | {n}
        packet = encode(Image.new("RGB", (336, 196), (10, 22, 33)), 0)
        size = HEADER.unpack_from(packet)[1]
        body = packet[8 : 8 + size]
        cases = {"v": {"asks": asks, "n": n}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "v.tape"
            packets = [HEADER.pack(i * 1000, size) + body for i in range(n)]
            path.write_bytes(b"".join(COUNT_FIELD.pack(len(p)) + p for p in packets))
            fixed = root / "compressed.bin"
            fixed.write_bytes(
                COUNTER.pack(n)
                + b"".join(packets[i].ljust(len(packet), b"\0") for i in spread(n, 192))
            )
            validate_source(path, n, fixed)
            chunk = root / "012"
            chunk.mkdir()
            design = (
                Path(__file__).resolve().parents[1]
                / "docs/history/lvbench_manifest/jitter_design.json"
            )
            (chunk / "design.json").symlink_to(design)
            self.assertEqual(reader.sha(design), DESIGN)

            def fake(images):
                return np.tile(np.arange(DIM), (4, 1))

            for w, cap in CAPS.items():
                d = chunk / f"gpu-{w}"
                folder = d / "shards/s0/v"
                folder.mkdir(parents=True)
                (d / "tapes").mkdir()
                (d / "tapes/v").symlink_to(path)
                (d / "design.json").symlink_to(design)
                (d / "control").mkdir()
                write(d / "control/queue_status.json", {"state": "complete"})
                write(d / "cases.json", cases)
                write(
                    d / "protocol.json",
                    {
                        "phases": dict(PHASES),
                        "reserve": w,
                        "cap": cap,
                        "policy": POLICY[w],
                    },
                )
                write(d / "frozen_hashes.json", {"design.json": DESIGN})
                x = DeferredRecent(w, POLICY[w], cap)
                snapshot = {}
                for p in packets:
                    x.push(p, fake)
                    if x.n in stops:
                        x.finish(fake)
                        (folder / f"{x.n}.bin").write_bytes(x.dump())
                        snapshot[x.n] = {
                            "n": x.n,
                            "times": list(x.entries)[-16:],
                            "scores": list(range(192)),
                        }
                rows = {
                    u: {phase: snapshot[q["start"] + delta] for phase, delta in PHASES}
                    for u, q in asks.items()
                }
                meas = {"peak": x.size, "query_batches": [0] * len(stops), "totals": {}}
                write(
                    d / "expected.json",
                    {"v": {"deferred": meas, "immediate": {"totals": {"inputs": n}}}},
                )
                write(
                    folder.parent / "v.json",
                    {
                        "rows": rows,
                        "measurement": meas,
                        "hashes": {p.name: reader.sha(p) for p in folder.iterdir()},
                    },
                )
            tasks, _, records, _ = validate(root, "012", cases, prompts, gold)
            self.assertEqual(len(tasks["v"]), 4)
            self.assertEqual([records[u]["stored"]["R0_W32"] for u in us], [1] * 4)
            self.assertEqual(
                [records[u]["hits"]["R0_uniform"] for u in us], [1, 0, 1, 1]
            )


if __name__ == "__main__":
    unittest.main()
