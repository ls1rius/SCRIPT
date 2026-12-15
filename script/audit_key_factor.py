"""Post-hoc priority ranges and explicit-time routing for the verified factorial."""

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_key_factor import ARMS, build, evidence, read, reader, write
from script.report_reference_mask import contrast
from script.run_equal_ties import tied
from script_core.clock_query import nearest, target
from script_core.packet_key8 import Key8

DESIGN = "9f48901d16ac8203b21b72752f672670e27957d0132fc4764203fb2951af9fbe"


def audit(root, clock):
    src = root / "gpu"
    assert reader.sha(root / "followup.json") == DESIGN
    for d in (src, clock):
        reader.clean.verify(d)
    full = read(root / "report.json")
    assert full["complete"] and read(src / "report.json")["exact"]
    rows = {r["uid"]: r for r in full["rows"]}
    origin = Path(read(src / "protocol.json")["key8"])
    assert origin == Path(read(clock / "protocol.json")["source"])
    routed = {r["uid"]: r for r in read(clock / "report.json")["rows"]}
    timed = read(clock / "cases.json")
    for j in range(3):
        part = root / f"part-{j}"
        reader.clean.verify(part)
        tasks, gate, lookup = build(src, j)
        assert tasks == read(part / "cases.json") and gate == read(part / "gate.json")
        prior = origin / part.name
        gold = read(Path(read(prior / "protocol.json")["old"]) / "evaluation.json")
        for k, qs in read(prior / "queries.json").items():
            grid = Key8.restore((prior / "banks" / k).read_bytes()).times()
            for u, q in qs.items():
                r = rows[u]
                key, known, chosen, refs = lookup[u]
                assert k == key == r["key"] == routed[u]["key"] and r["from"] == refs
                if u in tasks.get(k, {}):
                    known.update(read(part / "shards/s0" / (u + ".json")))
                y = gold[u]["answer"]
                t = target(q["query"])
                assert routed[u]["clock"] == (t is not None)
                if t is not None:
                    c = read(clock / "shards/s0" / (u + ".json"))["route8"]
                    assert c["times"] == nearest(grid, t) == timed[k][u]["times"]
                    assert (
                        q["prompt"] == timed[k][u]["prompt"]
                        and c["image_tokens"] == 1344
                    )
                    pick = evidence(c["raw"], y)["pred"]
                r.update(answer=y, timed=t is not None, targets={}, ok={}, pred={})
                for a in ARMS:
                    z = known[refs[a]]
                    assert (
                        z["times"] == chosen[a]
                        and evidence(z["raw"], y) == r["scores"][a]
                    )
                    r["targets"][a] = tied(z["raw"])
                    r["pred"][a] = pick if r["timed"] else r["scores"][a]["pred"]
                    r["ok"][a] = r["pred"][a] == y
                assert r["ok"]["i1"] == routed[u]["ok"]["route8"]
                r["ok"]["scan"] = routed[u]["ok"]["route5461"]
    assert len(rows) == 1274 and sum(r["timed"] for r in rows.values()) == 178
    rules = {}
    for order in itertools.permutations(range(4)):
        score = {
            a: sum(
                "ABCD"[next(i for i in order if i in r["targets"][a])] == r["answer"]
                for r in rows.values()
            )
            for a in ARMS
        }
        rules["".join("ABCD"[i] for i in order)] = score
    assert rules["ABCD"] == full["correct"]
    spans = {}
    for name, info in full["effects_pp"]["accuracy"].items():
        effects = [
            sum(score[k] * v for k, v in info["terms"].items())
            for score in rules.values()
        ]
        spans[name] = [min(effects), max(effects)]
    routed_counts = {}
    for label, subset in [
        ("all", list(rows.values())),
        ("clock", [r for r in rows.values() if r["timed"]]),
        ("other", [r for r in rows.values() if not r["timed"]]),
    ]:
        routed_counts[label] = {
            "n": len(subset),
            "correct": {a: sum(r["ok"][a] for r in subset) for a in [*ARMS, "scan"]},
            "vs": {b: contrast(subset, {"i4": 1, b: -1}) for b in ["i1", "m4", "scan"]},
        }
    return {"at": reader.now(), "spans": spans, "rules": rules, "routed": routed_counts}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clock", type=Path, required=True)
    a = p.parse_args()
    d = audit(a.out.resolve(), a.clock.resolve())
    write(a.out / "audit.json", d)
    print(d["spans"], d["routed"]["all"])
