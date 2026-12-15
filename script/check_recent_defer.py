"""Compare all serialized retrieval boundaries and image-encoder counters."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_recent_defer import CAPS, DESIGN, ORIG, read, reader, write
from script_core.capacity_curve import top16
from script_core.pooled_key8 import LIMIT
from script_core.recent_defer import DeferredRecent
from script_core.recent_key8 import RecentKey8


def verify_case(
    baseline,
    out,
    key,
    c,
    expected,
    immediate,
    w,
    cap,
    schedule=(("E30", 0), ("L600", 570)),
    policy="longest",
):
    d1 = baseline / "shards/s0"
    d2 = out / "shards/s0"
    a = read(d1 / (key + ".json"))
    b = read(d2 / (key + ".json"))
    assert a["counts"]["peak"] == immediate["peak"]
    assert a["counts"]["inputs"] == immediate["totals"]["inputs"]
    assert a["counts"]["committed"] == c["n"] == immediate["totals"]["encoded"]
    assert b["measurement"] == expected
    triggers = sorted(
        {c["n"]} | {q["start"] + lag for q in c["asks"].values() for _, lag in schedule}
    )
    assert len(triggers) == len(expected["query_batches"])
    assert max(expected["query_batches"]) <= cap // 4 and expected["peak"] <= LIMIT
    assert a["hashes"] == b["hashes"] and set(a["hashes"]) == {
        f"{n}.bin" for n in triggers
    }
    checked = {}
    for n in triggers:
        name = f"{n}.bin"
        p = d1 / key / name
        q = d2 / key / name
        assert reader.sha(p) == reader.sha(q) == a["hashes"][name]
        raw = q.read_bytes()
        assert p.read_bytes() == raw
        x = RecentKey8.restore(raw, w)
        y = DeferredRecent.restore(raw, w, policy, cap)
        assert x.n == n == y.n and not y.pending and y.dump() == x.dump() == raw
        checked[n] = list(y.entries)
    assert a["rows"] == b["rows"] and set(a["rows"]) == set(c["asks"])
    for uid, phases in b["rows"].items():
        assert set(phases) == dict(schedule).keys()
        for phase, lag in schedule:
            record = phases[phase]
            n = c["asks"][uid]["start"] + lag
            assert record["n"] == n and len(record["scores"]) == 192
            assert top16(checked[n], record["scores"], range(192)) == [
                int(t) for t in record["times"]
            ]
    return {
        "states": len(triggers),
        "reads": len(schedule) * len(c["asks"]),
        "immediate_inputs": a["counts"]["inputs"],
        **expected["totals"],
    }


def check(root):
    assert reader.sha(root / "design.json") == DESIGN
    reports = {}
    for w, cap in CAPS.items():
        d = root / f"gpu-{w}"
        baseline = Path(read(d / "protocol.json")["baseline"])
        for folder, digest in [(d, DESIGN), (baseline, ORIG)]:
            reader.clean.verify(folder)
            assert reader.sha(folder / "design.json") == digest
            assert read(folder / "control/queue_status.json")["state"] == "complete"
            assert read(folder / "protocol.json")["reserve"] == w
        expected = read(d / "expected.json")
        measured = read(root / "caps.json")["results"][str(w)]
        cases = read(d / "cases.json")
        assert cases == read(baseline / "cases.json") and len(cases) == 12
        assert set(cases) == set(expected) == set(measured["rows"])
        records = {}
        for k, c in cases.items():
            assert (d / "tapes" / k).samefile(baseline / "tapes" / k)
            spec = measured["rows"][k]
            assert expected[k] == spec[f"longest_{cap}"]
            records[k] = verify_case(
                baseline, d, k, c, expected[k], spec["immediate_192"], w, cap
            )
        totals = sum((Counter(v) for v in records.values()), Counter())
        assert (
            totals["encoded"] + totals["skipped"] == 54198
            and totals["states"] == 232
            and totals["reads"] == 222
        )
        bound = read(root / "simulation.json")["results"][str(w)]["bound"]
        assert totals["encoded"] >= bound["min_encoded"]
        totals.update({"scores": totals["reads"] * 192, "frames": totals["reads"] * 16})
        reports[str(w)] = {
            "exact": True,
            "totals": dict(totals),
            "peak": max(v["peak"] for v in expected.values()),
            "max_read_batches": max(max(v["query_batches"]) for v in expected.values()),
            "bound": bound,
            "records": records,
        }
        print(w, totals)
    write(
        root / "verified.json",
        {"at": reader.now(), "complete": True, "writers": reports},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    check(p.parse_args().out.resolve())
