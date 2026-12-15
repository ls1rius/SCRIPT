"""Isolate within-half reversal from moving the two blocks, holding the slot clock fixed."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.run_history_reader import factorial, hit, pilot, read, reader, write


def local(case, scores):
    factorial(case, scores)
    ref = case["arms"]["spread16"]
    a, b = ref[:8], ref[8:]
    case["arms"].update(
        first8=a, first8_rev=a[::-1], early_rev=a[::-1] + b, late_rev=a + b[::-1]
    )
    case["clock"].update(first8=a, first8_rev=a, early_rev=ref, late_rev=ref)
    case["archived"]["first8"] = scores["first8"]
    assert all(sorted(seq) == case["clock"][k] for k, seq in case["arms"].items())


def prepare(source, out, blocks=None):
    if out.exists():
        raise ValueError(out)
    plan = read(source / "protocol.json")
    assert plan["method"] in ["history-order-v1", "history-order-replication-v1"]
    assert not plan["large"] and read(source / "report.json")["complete"]
    cases = read(source / "cases.json")
    hashes = read(source / "frozen_hashes.json")
    ids = read(source / "pilot.json")
    for rel in ["cases.json", "protocol.json", "pilot.json", "meta/data.jsonl"] + [
        f"frames/{uid}.npy" for uid in cases
    ]:
        assert reader.sha(source / rel) == hashes[rel]
    if blocks:
        assert read(blocks / "protocol.json")["source"] == str(source)
        assert read(blocks / "report.json")["complete"]
        previous = read(blocks / "cases.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (source / "meta/data.jsonl").read_text().splitlines())
    }
    stats = {}
    for uid, case in cases.items():
        pair, branch = uid.rsplit("_", 1)
        local(case, read(source / "shards/s0" / f"{uid}.json"))
        if blocks:
            saved = read(blocks / "shards/s0" / f"{uid}.json")
            for arm in ["within", "swap_halves"]:
                assert previous[uid]["arms"][arm] == case["arms"][arm]
                assert previous[uid]["clock"][arm] == case["clock"][arm]
                case["archived"][arm] = saved[arm]
        stats[uid] = {
            k: hit(
                [case["times"][j] for j in idx],
                labels[pair]["evidence_intervals"][branch],
            )
            for k, idx in case["arms"].items()
        }
    arms = list(next(iter(cases.values()))["arms"])
    out.mkdir(parents=True)
    (out / "frames").symlink_to(source / "frames", target_is_directory=True)
    (out / "meta").mkdir()
    for rel in ["pilot.json", "meta/data.jsonl"]:
        shutil.copyfile(source / rel, out / rel)
    write(out / "cases.json", cases)
    write(
        out / "coverage.json",
        {
            "by_branch": stats,
            "pair_total": {
                k: sum(all(stats[i + "_" + b][k] for b in "AB") for i in ids)
                for k in arms
            },
        },
    )
    protocol = {
        "method": "history-local-order-v1",
        "at": reader.now(),
        "model": plan["model"],
        "large": False,
        "compare_anchor": True,
        "pairs": len(ids),
        "source": str(source),
        "blocks": str(blocks) if blocks else None,
        "arms": arms,
        "primary": [["first8", "first8_rev"]],
        "secondary": [
            ["spread16", m]
            for m in [
                "reverse",
                "swap_halves",
                "within",
                "early_rev",
                "late_rev",
                "first8",
            ]
        ]
        + [["late_rev", "early_rev"]],
        "notes": "Exploratory follow-up after observing both full reversal results. Do the early eight sampled frames depend on their internal order with no late context? At full length, separately reverse early or late RGB, keeping slot clocks. No new independent sample.",
    }
    pilot.freeze(out, arms=arms, protocol=protocol)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=Path)
    a = p.parse_args()
    prepare(
        a.source.resolve(), a.out.resolve(), a.blocks.resolve() if a.blocks else None
    )
