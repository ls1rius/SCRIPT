"""Check the actual readout against admitted packets and all answer tie orders."""

import argparse
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_equal_ties import tied
from script.run_prefix_delay import HEADER, inputs, read, reader, tape, write
from script_core.clock_query import target
from script_core.packet_key8 import ROOM
from script_core.reserved_index import fit


def run(root):
    outcome = read(root / "report.json")
    assert outcome["complete"]
    probe = Path(read(root / "part-0/protocol.json")["probe"])
    reader.clean.verify(probe)
    src = Path(read(probe / "protocol.json")["src"])
    reader.clean.verify(src)
    params = read(src / "protocol.json")
    cases, gold, _ = inputs(Path(params["base"]), Path(params["source"]))
    eligible = {
        u for q in cases.values() for u in q["early"] if target(q["stems"][u]) is None
    }
    index = {r["uid"]: r for r in outcome["rows"]}
    assert eligible == set(index) and len(index) == outcome["n"]
    shared = []
    byte_count = distinct = 0
    ties = {}
    for p in sorted(root.glob("part-*")):
        reader.clean.verify(p)
        assert read(p / "control/queue_status.json")["state"] == "complete"
        for key, qs in read(p / "cases.json").items():
            paths = {f.name: f for f in (p / "data" / key).iterdir()}
            required = set()
            for uid, q in qs.items():
                row = index[uid]
                assert uid not in ties and key == gold[uid]["video"] == row["key"]
                assert row["selected"] == q["selections"]
                current = read(p / "shards/s0" / (uid + ".json"))
                prev_files = list(src.parent.glob(f"part-*/shards/s0/{uid}.json"))
                assert len(prev_files) == 1
                previous = read(prev_files[0])
                ties[uid] = {}
                for a, times in row["selected"].items():
                    phase = a.split("_")[0]
                    rec = current[a]
                    assert rec["times"] == times and rec["image_tokens"] == 1344
                    assert len(times) == len(set(times)) == 16 and times == sorted(
                        times
                    )
                    assert max(times) < cases[key]["early"][uid] + (
                        570 if phase == "L600" else 0
                    )
                    lo, hi = gold[uid]["bounds"]
                    assert row["hits"][a] == any(lo <= t < hi for t in times)
                    required.update(f"{round(t * 1000)}.jpg" for t in times)
                    byte_count += len(times)
                    ties[uid][a] = tied(rec["raw"])
                    if previous[phase]["times"] == times:
                        delta = float(
                            np.max(
                                np.abs(np.subtract(rec["raw"], previous[phase]["raw"]))
                            )
                        )
                        shared.append(
                            (
                                delta,
                                int(
                                    np.argmax(rec["raw"])
                                    != np.argmax(previous[phase]["raw"])
                                ),
                            )
                        )
            assert required == set(paths)
            checked = set()
            with (probe / "tapes" / key).open("rb") as f:
                for ordinal, v in enumerate(tape(f)):
                    if v is None:
                        continue
                    stamp, _ = HEADER.unpack_from(v)
                    assert stamp // 1000 == ordinal
                    name = f"{stamp}.jpg"
                    if name in required:
                        assert paths[name].read_bytes() == fit(v, ROOM)[8:]
                        checked.add(name)
            assert checked == required
            distinct += len(checked)
    assert set(ties) == eligible and byte_count == 96 * len(index)
    rules = {}
    for order in permutations(range(4)):
        rule = "".join("ABCD"[i] for i in order)
        rules[rule] = {
            a: sum(
                "ABCD"[next(i for i in order if i in q[a])] == gold[u]["answer"]
                for u, q in ties.items()
            )
            for a in outcome["totals"]["ok"]
        }
    assert rules["ABCD"] == outcome["totals"]["ok"]
    checks = {}
    for name, test in outcome["results"].items():
        left, right = test["ok"]["terms"]
        deltas = [t[left] - t[right] for t in rules.values()]
        assert abs(np.mean(deltas) - len(index) * test["ties"]["mean"]) < 1e-8
        checks[name] = [min(deltas), max(deltas)]
    obj = {
        "at": reader.now(),
        "slots": byte_count,
        "distinct": distinct,
        "replayed": len(shared),
        "max_score_diff": max(x[0] for x in shared),
        "prediction_changes": sum(x[1] for x in shared),
        "tie_ranges": checks,
    }
    print(obj)
    write(root / "answers_check.json", {**obj, "priority": rules})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
