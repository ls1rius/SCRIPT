"""Secondary route replay and tie audit of the compact mixed-6-bit reader."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_pack6_shift import build, contrast, read, reader, write
from script.run_equal_ties import tied
from script.run_pack6_shift import ROOM, SMALL, Key8, PackedStream
from script_core.clock_query import nearest, target

DESIGN = "c0bed4a4ef8c7fc35ca52ecc94c35ec02df9ec88e201dd03e0657d4c2a32024b"


def collect(root, clock):
    assert reader.sha(root / "route_design.json") == DESIGN
    src = root / "gpu"
    for path in (src, clock):
        reader.clean.verify(path)
    prior = read(clock / "report.json")
    base = read(root / "report.json")
    assert base["complete"] and prior["complete"]
    source = Path(read(src / "protocol.json")["source"])
    assert source == Path(read(clock / "protocol.json")["source"])
    timed = read(clock / "cases.json")
    routed = {r["uid"]: r for r in prior["rows"]}
    rows = {r["uid"]: r for r in base["rows"]}
    assert len(rows) == len(routed) == 1274
    for j in range(3):
        part = root / f"part-{j}"
        old = source / part.name
        reader.clean.verify(part)
        reader.clean.verify(old)
        tasks, routes, gate = build(src, old)
        assert tasks == read(part / "cases.json") and gate == read(part / "gate.json")
        gold = read(Path(read(old / "protocol.json")["old"]) / "evaluation.json")
        for k, qs in read(old / "queries.json").items():
            rec = read(src / "shards/s0" / (k + ".json"))
            bank = Key8.restore((old / "banks" / k).read_bytes())
            packed = src / "shards/s0" / (k + ".packed")
            assert reader.sha(packed) == rec["sha"]
            x = PackedStream.restore(packed.read_bytes())
            assert not x.pending and x.n == bank.n
            assert b"".join(v[:ROOM] for v in x.entries.values()) == b"".join(
                bank.storage[4 + i * SMALL : 4 + i * SMALL + ROOM] for i in range(192)
            )
            for i, (u, q) in enumerate(qs.items()):
                r = rows[u]
                assert r["key"] == routed[u]["key"] == gold[u]["video"] == k
                assert r["from"] == routes[u] and "answer" not in r
                r["answer"] = gold[u]["answer"]
                anchor = read(old / "shards/s0" / (u + ".json"))["key8"]
                results = {"key8": anchor}
                if u in tasks.get(k, {}):
                    results.update(read(part / "shards/s0" / (u + ".json")))
                for a in ["A", "B"]:
                    z = results[routes[u][a]]
                    assert z["times"] == rec["choices"][a][i]
                    assert r["pred"][a] == "ABCD"[np.argmax(z["raw"])]
                r["targets"] = {
                    a: tied(results[routes[u].get(a, a)]["raw"]) for a in ("key8", "A")
                }
                t = target(q["query"])
                r["timed"] = t is not None
                assert r["timed"] == routed[u]["clock"]
                if r["timed"]:
                    check = timed[k][u]
                    assert check["prompt"] == q["prompt"] and check["times"] == nearest(
                        bank.times(), t
                    )
                    y = read(clock / "shards/s0" / (u + ".json"))["route8"]
                    assert y["times"] == check["times"] and y["image_tokens"] == 1344
                    letter = "ABCD"[np.argmax(y["raw"])]
                for a in ["A", "B", "key8"]:
                    p = letter if r["timed"] else r["pred"][a]
                    r["pred"]["route_" + a] = p
                    r["ok"]["route_" + a] = p == r["answer"]
                assert r["ok"]["route_key8"] == routed[u]["ok"]["route8"]
                r["ok"]["route5461"] = routed[u]["ok"]["route5461"]
    assert sum(x["timed"] for x in rows.values()) == 178
    return list(rows.values())


def report(root, clock):
    rows = collect(root, clock)
    result = {}
    for group, d in [
        ("all", rows),
        ("clock", [x for x in rows if x["timed"]]),
        ("other", [x for x in rows if not x["timed"]]),
    ]:
        pairs = {}
        for a, b in [
            ("A", "B"),
            ("route_A", "route_B"),
            ("route_A", "route_key8"),
            ("route_A", "route5461"),
            ("route_A", "A"),
        ]:
            c = contrast(d, {a: 1, b: -1})
            if b != "route5461":
                c["changed"] = sum(r["pred"][a] != r["pred"][b] for r in d)
            pairs[a + "_vs_" + b] = c
        result[group] = {
            "n": len(d),
            "pairs": pairs,
            "correct": {a: sum(r["ok"][a] for r in d) for a in d[0]["ok"]},
        }
    rules = {}
    for order in itertools.permutations(range(4)):
        sample = [
            {
                "key": r["key"],
                "ok": {
                    a: "ABCD"[next(i for i in order if i in idx)] == r["answer"]
                    for a, idx in r["targets"].items()
                },
            }
            for r in rows
        ]
        rules["".join("ABCD"[i] for i in order)] = contrast(
            sample, {"A": 1, "key8": -1}
        )
    assert (
        rules["ABCD"]["ci_pp"]
        == read(root / "report.json")["comparisons"]["key8"]["ci_pp"]
    )
    write(root / "route.json", dict(result, at=reader.now(), rules=rules))
    print(result["all"], sum(v["ci_pp"][0] > -2 for v in rules.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clock", type=Path, required=True)
    a = p.parse_args()
    report(a.out.resolve(), a.clock.resolve())
