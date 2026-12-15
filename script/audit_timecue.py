"""Reconstruct picks from complete archives and check endpoint inclusion and paired credit."""

import sys, hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write_qa import Signal, sources, read, path_for
from script.run_lv_expand import sources as lv_sources


def audit(t, l):
    src = ROOT / read(t / "design.json")["source"]
    _, lu, meta, data = sources(src)
    choices = read(t / "choices.json")
    pins = read(t / "pins.json")
    assert choices.keys() == pins.keys() and len(pins) == 284
    counts = Counter()
    for k, x in choices.items():
        rows = [
            r
            for r, _ in Signal.restore(
                path_for(src, lu, k, "P", data).read_bytes()
            ).read()
        ]
        assert len(rows) == 8 and rows == sorted(rows)

        def best(seq):
            return sorted(sorted(seq, key=lambda r: -(r[3] // 2**32))[:2])

        for mode, items in dict(
            O=rows[:2], T=best(rows[4:]), E=best(rows[:4]), L=best(rows), U=rows[1:6:4]
        ).items():
            assert [r[0] for r in items] == x["picks"][mode]
            assert [r[1] for r in items] == x["times"][mode]
        assert hashlib.sha256((t / "pins" / k).read_bytes()).hexdigest() == pins[k]
    cpu = {r["uid"]: r for r in read(t / "cpu_report.json")["rows"]}
    for r in read(t / "pin_report.json")["rows"]:
        u = r["uid"]
        q = meta[u]
        if not r["V"] or q["task"] != "HSR":
            continue
        for a in "LZ":
            hit = all(
                any(4 * lo <= i <= 4 * hi for i in r["arms"][s][a]["ids"])
                for s in "AB"
                for lo, hi in q["evidence_intervals"][s]
            )
            counts[a, hit, cpu[u]["both"][a]] += 1
    print("TwinPast", counts)
    src = ROOT / read(l / "design.json")["source"]
    _, _, dense = lv_sources(src)
    labels = read(ROOT / read(dense / "design.json")["labels"])["rows"]
    intervals = {
        r["uid"]: r["interval"] for r in labels if r["interval"] and not r["clock"]
    }
    jobs = read(l / "endpoint_inputs.json")
    hits = read(l / "endpoint_hits.json")
    orig = read(src / "assignments.json")
    diffs = Counter()
    for u, (lo, hi) in intervals.items():
        base = orig[u]["times"]["E"]
        new = jobs[u]["views"]["Z"] if u in jobs else base
        if u in jobs:
            assert sorted(base) == jobs[u]["views"]["E"]
            assert len(set(new) & set(base)) == 16 - int(jobs[u]["changed"])
        b, z = [int(any(lo <= x < hi for x in times)) for times in (base, new)]
        if u in jobs:
            assert hits[u] == dict(E=b, Z=z)
        diffs[b, z] += 1
    print("LVBench", diffs)
    assert sum(diffs.values()) == 1089


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
