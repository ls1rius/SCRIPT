"""Verify each variable-delay bank and construct isolated reader inputs."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_jitter import (
    CHUNKS,
    DESIGN,
    HEADER,
    PHASES,
    cohort,
    jitter,
    read,
    reader,
    tape,
    write,
)
from script.run_deferred_transfer import CAPS, POLICY, freeze
from script_core.capacity_curve import top16
from script_core.local_read import select
from script_core.packet_key8 import ROOM
from script_core.pooled_key8 import LIMIT
from script_core.recent_key8 import RecentKey8
from script_core.reserved_index import fit

ARMS = ("W8", "W32", "uniform")


def load(root):
    assert reader.sha(root / "design.json") == DESIGN
    paths = {k: Path(v) for k, v in read(root / "sources.json").items()}
    groups, prompts, gold = cohort(**paths)
    assert groups == read(root / "cases.json")
    return groups, prompts, gold, paths["source"]


def validate(root, part, cases, prompts, gold):
    chunk = root / part
    assert reader.sha(chunk / "design.json") == DESIGN
    dirs = {w: chunk / f"gpu-{w}" for w in CAPS}
    costs = {w: Counter() for w in CAPS}
    peak = {w: 0 for w in CAPS}
    max_read = {w: 0 for w in CAPS}
    for w, d in dirs.items():
        reader.clean.verify(d)
        assert (
            reader.sha(d / "design.json") == DESIGN and read(d / "cases.json") == cases
        )
        p = read(d / "protocol.json")
        assert (
            p["cap"] == CAPS[w]
            and p["reserve"] == w
            and p["policy"] == POLICY[w]
            and p["phases"] == dict(PHASES)
        )
        assert read(d / "control/queue_status.json")["state"] == "complete"
    tasks, images, rows = {}, {}, {}
    for k, c in cases.items():
        if c["asks"]:
            tasks[k], images[k] = {}, {}
        triggers = {
            q["start"] + delay for q in c["asks"].values() for _, delay in PHASES
        } | {c["n"]}
        packets = {}
        snapshots = {}
        data = {}
        for w, d in dirs.items():
            assert (d / "tapes" / k).samefile(root / (k + ".tape"))
            folder = d / "shards/s0"
            rec = read(folder / (k + ".json"))
            predicted = read(d / "expected.json")[k]
            meas = rec["measurement"]
            assert meas == predicted["deferred"] and meas["peak"] <= LIMIT
            assert (
                len(meas["query_batches"]) == len(triggers)
                and max(meas["query_batches"]) <= CAPS[w] // 4
            )
            costs[w].update(meas["totals"])
            costs[w].update(
                immediate_inputs=predicted["immediate"]["totals"]["inputs"],
                states=len(triggers),
            )
            peak[w] = max(peak[w], meas["peak"])
            max_read[w] = max(max_read[w], max(meas["query_batches"]))
            assert rec["hashes"] == {
                f.name: reader.sha(f) for f in (folder / k).iterdir()
            }
            assert set(rec["hashes"]) == {f"{t}.bin" for t in triggers}
            for n in triggers:
                raw = (folder / k / f"{n}.bin").read_bytes()
                x = RecentKey8.restore(raw, w)
                assert (
                    x.n == n and not x.pending and x.dump() == raw and x.size <= LIMIT
                )
                for i, v in x.entries.items():
                    assert packets.setdefault(i, v) == v
                snapshots[w, n] = x
            data[w] = rec["rows"]
            assert set(data[w]) == set(c["asks"])
        for u, q in c["asks"].items():
            label = gold[u]
            lo, hi = label["bounds"]
            assert (
                q["start"] == hi + jitter(u)
                and label["video"] == k
                and prompts[k][u]["query"] == q["stem"]
            )
            row = {
                "key": k,
                "uid": u,
                "offset": jitter(u),
                "stored": {},
                "hits": {},
                "times": {},
            }
            for phase, delay in PHASES:
                stop = q["start"] + delay
                for w in CAPS:
                    z = data[w][u][phase]
                    x = snapshots[w, stop]
                    times = [
                        HEADER.unpack_from(v)[0] / 1000 for v in x.entries.values()
                    ]
                    assert z["n"] == stop and z["times"] == top16(
                        times, z["scores"], range(192)
                    )
                    options = {f"W{w}": z["times"]}
                    if w == 32:
                        options["uniform"] = select(times, z["scores"])["uniform"]
                    for name, seq in options.items():
                        tag = phase + "_" + name
                        assert (
                            seq == sorted(set(seq))
                            and len(seq) == 16
                            and seq[-1] < stop
                        )
                        row["times"][tag] = seq
                        row["stored"][tag] = int(any(lo <= t < hi for t in times))
                        row["hits"][tag] = int(any(lo <= t < hi for t in seq))
                        assert row["hits"][tag] <= row["stored"][tag]
                        for t in seq:
                            v = x.entries[int(t)]
                            stamp, size = HEADER.unpack_from(v)
                            assert stamp == round(t * 1000)
                            raw = v[8 : 8 + size]
                            assert images[k].setdefault(f"{stamp}.jpg", raw) == raw
            assert (
                row["stored"]["R0_W32"]
                and not row["hits"]["R32_uniform"]
                and not row["hits"]["R568_uniform"]
            )
            assert len(row["times"]) == 9
            tasks[k][u] = {
                "prompt": prompts[k][u]["prompt"],
                "selections": row["times"],
            }
            rows[u] = row
        with (root / (k + ".tape")).open("rb") as f:
            for i, packet in enumerate(tape(f)):
                if i in packets:
                    v = packets.pop(i)
                    stamp, size = HEADER.unpack_from(v)
                    assert stamp // 1000 == i and fit(packet, ROOM) == v[: 8 + size]
        assert i + 1 == c["n"] and not packets
    bank = {
        str(w): {
            "peak": peak[w],
            "max_read_batches": max_read[w],
            "totals": dict(costs[w]),
        }
        for w in CAPS
    }
    return tasks, images, rows, bank


def prepare(root, part):
    groups, prompts, gold, source = load(root)
    tasks, images, rows, bank = validate(root, part, groups[part], prompts, gold)
    chunk = root / part
    out = chunk / "qa"
    out.mkdir()
    for k, files in images.items():
        d = out / "data" / k
        d.mkdir(parents=True)
        for name, raw in files.items():
            (d / name).write_bytes(raw)
    k = next(iter(tasks))
    u = next(iter(tasks[k]))
    archive = Path(read(source / "protocol.json")["key8"])
    (file,) = archive.glob(f"part-*/shards/s0/{u}.json")
    g = read(file)["key8"]
    (out / "gate.key8").symlink_to(source / "data" / (k + ".key8"))
    write(out / "gate.json", {"uid": u, "key": k, "times": g["times"], "raw": g["raw"]})
    write(out / "cases.json", tasks)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "model": str(reader.MODEL_7B),
            "questions": len(rows),
            "part": part,
        },
    )
    freeze(out, design=DESIGN)
    write(chunk / "verified.json", {"rows": rows, "bank": bank})
    print(part, len(rows), bank, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", choices=list(CHUNKS), required=True)
    a = p.parse_args()
    prepare(a.out.resolve(), a.chunk)
