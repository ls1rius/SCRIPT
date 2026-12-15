"""Capacity and provenance audit with frozen model-generated observations."""

from pathlib import Path
import sys, time
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_slot_notes import read, reader, write, restore
from script_core.packet_key8 import SMALL
from script_core.versioned_notes import VersionedNotes, LOG, spread, COUNT, HEADER

DESIGN = "a392eaa72893c0b775b73193b11ef19afe361ad39fab91c1701aaea6723333c5"


def replay(k, dst, bank, notes, limit):
    memory = VersionedNotes(k, limit)
    slots = [
        bytes(bank.storage[4 + i * SMALL : 4 + (i + 1) * SMALL]) for i in range(192)
    ]
    check = 0
    elapsed = 0
    for i, (slot, note) in enumerate(zip(slots, notes, strict=True)):
        start = time.process_time()
        memory.push(slot, note)
        elapsed += time.process_time() - start
        assert len(memory.state) == LOG + limit <= 2**20
        if i in (0, 63, 127, 128, 165, 191):
            memory = VersionedNotes.restore(bytes(memory.state))
            assert memory.history()[-1]["model_observation"] == tuple(note)
            check += 1
    path = dst / (k + ".bin")
    path.write_bytes(memory.state)
    memory = VersionedNotes.restore(path.read_bytes())
    rows = memory.history()
    assert rows[-1]["ordinal"] == 191 and rows[-1]["active_at_snapshot"]
    if rows[0]["ordinal"] > 0:
        try:
            memory.history(as_of=rows[0]["ordinal"] - 1)
        except LookupError:
            pass
        else:
            raise ValueError("expired history returned")
    counts = Counter()
    for i, p in enumerate(slots):
        expected = p if i in spread(192, COUNT) else None
        assert memory.evidence(i) == expected
    for f in rows:
        i = f["ordinal"]
        assert f["source"] == k and f["ms"] == HEADER.unpack_from(slots[i])[0]
        assert f["model_observation"] == tuple(notes[i]) and f["image_live"] == (
            memory.evidence(i) is not None
        )
        counts["retained"] += 1
        counts["live" if f["image_live"] else "expired"] += 1
        counts["usable"] += int(any(notes[i]))
        counts["linked"] += int(f["association_inferred"])
        counts["superseded"] += int(f["superseded_by"] is not None)
        counts["conflict"] += int(f["conflicts_with"] is not None)
        counts["relation"] += int(bool(f["candidate_relation"]))
        counts["repeated"] += int(f["description_change"] is False)
        counts["changed"] += int(f["description_change"] is True)
        if f["conflicts_with"] is not None:
            past = memory.history(as_of=i - 1, episode=f["local_episode"])
            older = next(r for r in past if r["ordinal"] == f["conflicts_with"])
            assert older["superseded_by"] is None and older["posture"] != f["posture"]
    for mention in set(r["subject_phrase"] for r in rows) - {None}:
        last = memory.latest(mention)
        assert last["ordinal"] == max(
            f["ordinal"] for f in rows if f["subject_phrase"] == mention
        )
        counts["queried_subjects"] += 1
        counts["stale_latest"] += int(not last["active_at_snapshot"])
    return dict(
        counts=dict(counts),
        checks=check,
        writer_cpu=elapsed,
        used=memory.header[-1],
        bytes=len(memory.state),
        sha=reader.sha(path),
    )


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = ROOT / read(root / "design.json")["source"] / "7b"
    reader.clean.verify(src)
    out = src / "shards/s0"
    stats = {}
    for n in [4096, 8192, 16384]:
        d = root / str(n)
        d.mkdir(exist_ok=True)
        records = {}
        totals = Counter()
        for k in read(src / "protocol.json")["keys"]:
            p = out / (k + ".bin")
            assert reader.sha(p) == read(out / (k + ".json"))["sha"]
            bank, notes = restore(p.read_bytes())
            assert (src / "banks" / k).read_bytes() == bank.storage
            records[k] = replay(k, d, bank, notes, n)
            totals.update(records[k]["counts"])
        assert len(records) == 12
        stats[str(n)] = dict(totals=dict(totals), records=records)
        print(n, totals, flush=True)
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            design=DESIGN,
            model_caption_replay=True,
            stats=stats,
            code=[
                reader.sha(Path(__file__)),
                reader.sha(ROOT / "script_core/versioned_notes.py"),
            ],
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
