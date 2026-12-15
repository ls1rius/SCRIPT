"""Independent JPEG and prefix check using admitted packets, without answering."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_delay import classify
from script.run_prefix_delay import ARMS, HEADER, read, reader, tape, write
from script_core.delay_protocol import profile
from script_core.packet_key8 import ROOM
from script_core.reserved_index import fit


def verify(root):
    src = root / "gpu"
    reader.clean.verify(src)
    rank = read(root / "ranking.json")["rows"]
    total = unique = 0
    folder = src / "shards/s0"
    for key, case in read(src / "cases.json").items():
        rec = read(folder / (key + ".json"))
        expected = set()
        for u, item in rec["cases"].items():
            assert classify(item) == rank[u]
            early = case["early"][u]
            for a in ARMS:
                r = item[a]
                assert r["n"] == early + (0 if a == "E30" else 570)
                assert all(t < (early if a == "S600" else r["n"]) for t in r["chosen"])
                expected.update(round(t * 1000) for t in r["chosen"])
                total += len(r["chosen"])
        assert set(rec["hashes"]) == {f"{t}.jpg" for t in expected}
        seen = set()
        with (src / "tapes" / key).open("rb") as f:
            for i, packet in enumerate(tape(f)):
                if packet is None:
                    continue
                stamp, _ = HEADER.unpack_from(packet)
                assert stamp // 1000 == i
                if stamp in expected:
                    assert stamp not in seen
                    seen.add(stamp)
                    data = fit(packet, ROOM)
                    file = folder / key / f"{stamp}.jpg"
                    assert file.read_bytes() == data[8:]
                    assert reader.sha(file) == rec["hashes"][file.name]
        assert seen == expected
        unique += len(seen)
    assert total == profile(root).eligible * 3 * 16
    write(
        root / "packets.json",
        {"at": reader.now(), "complete": True, "total": total, "unique": unique},
    )
    print(total, unique)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args().out.resolve())
