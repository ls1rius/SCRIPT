"""Logical byte writes excluding allocator temporaries and audit I/O."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_small import sources, read, write, reader, Small, SIZE
from script_core.twin_small import HEAD, EVENT, WIDTH
from script_core.twin_edge import HEAD as EDGE_HEAD, SIZE as EDGE_SIZE
from script_core.twin_phase import SIZE as PHASE_SIZE
from script_core.twin_victim import SHADOW


def run(root):
    edge, src = sources(root)
    rec = read(root / "records.json")
    ref = read(edge / "records.json")
    phases = read(ROOT / read(root / "design.json")["source"] / "records.json")
    report = read(root / "report.json")
    assert report["complete"]
    result = {}
    for a, r in report["summary"].items():
        n = r["observations"]
        copies = accepted = 0
        four = a in ("P", "D")
        for k, v in rec.items():
            if four:
                z = ref[k]["arms"][a]
                accepted += z["accepted"]
            else:
                z = phases[k]["phases"][int(a == "odd")]
                accepted += z["writes"]
            copies += z["copies"]
        # Both writers physically assign the previous frame on every arrival.
        # Original also updates scratch candidate, then copies to accepted slot.
        # Small authorizes in-block upgrades directly into the current top two.
        old_frames = n + copies + accepted
        new_frames = n + r["writes"]
        old_bytes = (old_frames + 2 * len(rec)) * WIDTH + (
            n + len(rec)
        ) * EDGE_HEAD.size
        if not four:
            old_bytes += accepted * SHADOW.size
        new_bytes = (
            (new_frames + len(rec)) * WIDTH
            + (n + len(rec)) * HEAD.size
            + n * EVENT.size
        )
        result[a] = dict(
            old_slots=old_frames,
            new_slots=new_frames,
            old_bytes=old_bytes,
            new_bytes=new_bytes,
            reduction=1 - new_bytes / old_bytes,
            capacity_reduction=1 - SIZE / (EDGE_SIZE if four else PHASE_SIZE),
        )
        print(a, result[a])
    write(
        root / "writes.json",
        dict(report=reader.sha(root / "report.json"), summary=result),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
