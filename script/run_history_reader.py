"""History interventions with the same timestamps and input budgets across readers."""

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_online_pilot as pilot
from script_core.online_retention import hit

read, write, reader = pilot.read, pilot.write, pilot.reader
ENTRY = "script/run_history_reader.py"


def order_arms(case, pair, large):
    ref = case["arms"]["spread16"]
    assert len(ref) == 16 and sorted(set(ref)) == ref
    shuffled = ref.copy()
    random.Random(hashlib.sha256(("temporal-v1-" + pair).encode()).digest()).shuffle(
        shuffled
    )
    arms = {
        "spread16": ref,
        "reverse": ref[::-1],
        "shuffle": shuffled,
        "first8": ref[:8],
        "last8": ref[8:],
    }
    if large:
        arms["spread32"] = case["arms"]["spread32"]
    case["arms"] = arms
    case["clock"] = {"reverse": ref, "shuffle": ref}
    case.pop("sizes", None)


def factorial(case, stored):
    ref = case["arms"]["spread16"]
    assert case["arms"]["reverse"] == ref[::-1] and len(ref) == 16
    a, b = ref[:8], ref[8:]
    case["arms"] = {
        "spread16": ref,
        "reverse": ref[::-1],
        "swap_halves": b + a,
        "within": a[::-1] + b[::-1],
    }
    case["clock"] = {arm: ref for arm in case["arms"]}
    case["archived"] = {arm: stored[arm] for arm in ("spread16", "reverse")}


def prepare(out, source, large, blocks=False, replication=None, early_check=None):
    if out.exists():
        raise ValueError(out)
    hashes = read(source / "frozen_hashes.json")
    cases = read(source / "cases.json")
    for path in ["cases.json", "meta/data.jsonl", "pilot.json"] + [
        f"frames/{u}.npy" for u in cases
    ]:
        if reader.sha(source / path) != hashes[path]:
            raise ValueError(path)
    ids = read(source / "pilot.json")
    if early_check and (not large or blocks or replication or len(ids) != 89):
        raise ValueError("Expected a separate 89-pair 32B check")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (source / "meta/data.jsonl").read_text().splitlines())
    }
    stats = {}
    if blocks:
        base = read(source / "protocol.json")
        assert base["method"] == "history-order-v1" and base["large"] == large
        assert read(source / "report.json")["complete"]
    for uid, case in cases.items():
        i, b = uid.rsplit("_", 1)
        if blocks:
            factorial(case, read(source / "shards/s0" / f"{uid}.json"))
        else:
            order_arms(case, i, large)
            if early_check:
                a = case["arms"]["first8"]
                case["arms"]["first8_rev"] = a[::-1]
                case["clock"]["first8_rev"] = a
        stats[uid] = {
            k: hit([case["times"][j] for j in idx], labels[i]["evidence_intervals"][b])
            for k, idx in case["arms"].items()
        }
    arms = list(next(iter(cases.values()))["arms"])
    out.mkdir(parents=True)
    (out / "frames").symlink_to(source / "frames", target_is_directory=True)
    (out / "meta").mkdir()
    for p in ("pilot.json", "meta/data.jsonl"):
        shutil.copyfile(source / p, out / p)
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
    plan = {
        "method": "history-order-v1",
        "at": reader.now(),
        "arms": arms,
        "source": str(source),
        "model": str(reader.MODEL if large else reader.MODEL_7B),
        "large": large,
        "compare_anchor": not large,
        "pairs": len(ids),
        "primary": [["spread16", "reverse"]],
        "secondary": [
            ["spread16", "shuffle"],
            ["first8", "last8"],
            ["spread16", "first8"],
        ]
        + ([["spread32", "spread16"]] if large else []),
        "notes": "Exploratory on reused pairs. Reverse and shuffle permute only RGB within spread16, keeping slot times. Coverage always uses true source times. Test EOR separately as a positive control. First and last use halves of retained memory.",
    }
    if blocks:
        plan.update(
            method="history-halves-v1",
            compare_anchor=True,
            primary=[["spread16", "swap_halves"], ["spread16", "within"]],
            secondary=[["within", "reverse"], ["swap_halves", "reverse"]],
            notes="Exploratory decomposition. Swap halves preserves local order. Reverse within halves preserves block placement. Copy frozen anchor and reversal except for first-branch numerical replay. Only previously unseen permutations require further inference.",
        )
    if replication:
        if blocks or large or len(ids) != 89:
            raise ValueError("Expected the independent 89-pair 7B replication")
        plan.update(
            method="history-order-replication-v1",
            compare_anchor=False,
            notes=read(replication)["readout_primary"],
            selection=read(replication)["test"],
            preregistration=reader.sha(replication),
        )
    if early_check:
        check = read(early_check)
        if ids != check["ids"]:
            raise ValueError("different video pairs")
        plan.update(
            method="history-order-32b-followup-v1",
            primary=check["primary"],
            notes=check["notes"],
            design_sha=reader.sha(early_check),
        )
        plan["secondary"].append(["first8", "first8_rev"])
    pilot.freeze(out, arms=arms, protocol=plan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--large", action="store_true")
    ap.add_argument("--blocks", action="store_true")
    ap.add_argument("--replication", type=Path)
    ap.add_argument("--early-check", type=Path)
    ap.add_argument("--gpu", choices=["0123", "02", "13"])
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        prepare(out, a.source.resolve(), a.large, a.blocks, a.replication, a.early_check)
        return
    plan = read(out / "protocol.json")
    if a.cmd == "supervise":
        if not a.gpu:
            ap.error("Specify --gpu")
        if plan["large"]:
            from script import run_caption_32b as adaptive

            adaptive.ROOT = out / "runtime"
            adaptive.ENTRY = ENTRY
            adaptive.SLACK_MIB = 6144
            adaptive.supervise(out, list(a.gpu))
        else:
            reader.ROOT = out / "runtime"
            reader.ENTRY = ENTRY
            reader.GPU_COUNT = 1
            reader.LEASE_MIB = pilot.LEASE
            reader.supervise(out, list(a.gpu))
    elif a.cmd == "work":
        pilot.work(out, plan["arms"], large=plan["large"])
    else:
        from script.report_memory_study import report

        report(out)


if __name__ == "__main__":
    main()
