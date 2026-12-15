"""Replay fixed-capacity memory studies on the 7B TwinPast reader."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_online_pilot as pilot
from script_core.event_windows import windows
from script_core.online_retention import hit

reader = pilot.reader
read, write = pilot.read, pilot.write
ENTRY = "script/run_memory_study.py"


def event_plan():
    return {
        "method": "event-windows-v1",
        "arms": ["spread16", "single", "adjacent", "boundary", "shifted"],
        "primary": [["adjacent", "single"], ["adjacent", "shifted"]],
        "secondary": [
            ["boundary", "single"],
            ["adjacent", "spread16"],
            ["boundary", "spread16"],
        ],
        "diagnostic": True,
        "notes": "4fps center, adjacent +/-1, boundary nearest starts/ends, common random shift per pair. All except spread16 use privileged intervals. All arms contain exactly 16 distinct frames. Reject >5 intervals. Screening: net +5 pairs over both controls, then independent validation.",
    }


def resolution_plan():
    return {
        "method": "byte-matched-resolution-v1",
        "arms": ["spread16", "low16", "low48", "mixed32", "mixed32_low"],
        "primary": [["low48", "spread16"], ["mixed32", "spread16"]],
        "secondary": [
            ["low48", "low16"],
            ["mixed32", "mixed32_low"],
            ["low16", "spread16"],
        ],
        "diagnostic": False,
        "notes": "All allocations causal. Maximum RGB bytes 3161088 and 1344 visual tokens. Text/time labels counted separately. Short prefixes underfill. Prioritize low48 over mixed32 for a tie; screen at +5 pairs. Same-index mixed32_low isolates spatial detail.",
    }


def detail_plan():
    return {
        "method": "causal-spatial-quality-v1",
        "arms": ["spread16", "detail", "lottery", "oldest", "low32"],
        "primary": [["detail", "lottery"], ["detail", "spread16"]],
        "secondary": [
            ["detail", "oldest"],
            ["lottery", "low32"],
            ["low32", "spread16"],
        ],
        "diagnostic": False,
        "notes": "Same spread32 times for all four 32-frame arms. Keep at most eight high slots, permanently downgrade the rest on arrival. Prioritize local downsampling loss vs random priorities or oldest active high. Fixed RGB and visual token cap; extra timestamp tokens counted separately.",
    }


def prepare(out, source, method):
    if out.exists():
        raise ValueError("Use a new experiment root")
    if method.startswith("confirm_"):
        winner = method.removeprefix("confirm_")
        if winner not in {"low48", "mixed32", "detail", "low32"}:
            raise ValueError(winner)
        plan = {
            "method": method,
            "arms": ["spread16", winner, "spread32"],
            "primary": [[winner, "spread16"]],
            "secondary": [["spread32", "spread16"], [winner, "spread32"]],
            "diagnostic": False,
            "notes": "New 120 pairs. Only the selected method versus spread16 at matched RGB limit is primary. spread32 uses twice the RGB and token budget.",
        }
    elif method == "events":
        plan = event_plan()
    elif method == "resolution":
        plan = resolution_plan()
    elif method == "detail":
        plan = detail_plan()
    else:
        raise ValueError(method)
    cases = read(source / "cases.json")
    ids = read(source / "pilot.json")
    hashes = read(source / "frozen_hashes.json")
    for path in ["cases.json", "meta/data.jsonl", "pilot.json"] + [
        f"frames/{u}.npy" for u in cases
    ]:
        if reader.sha(source / path) != hashes[path]:
            raise ValueError(path)
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (source / "meta/data.jsonl").read_text().splitlines())
    }
    stats = {}
    for uid, case in cases.items():
        pair, b = uid.rsplit("_", 1)
        times = case["times"]
        spans = labels[pair]["evidence_intervals"][b]
        ref = case["arms"]["spread16"]
        seed = int(hashlib.sha256(("study-1213-" + pair).encode()).hexdigest()[:12], 16)
        if method.startswith("confirm_"):
            from script_core.memory_resolution import allocation, quality_replay

            if winner in ("low48", "mixed32"):
                idx, sizes = allocation(len(times))
            else:
                idx, sizes = quality_replay(source / "frames" / f"{uid}.npy", seed)
            extra = {winner: idx[winner], "spread32": case["arms"]["spread32"]}
            case["sizes"] = {winner: sizes[winner]}
            assert sum(sizes[winner]) <= 1344
        elif method == "events":
            extra = windows(times, spans, ref, seed)
        elif method == "resolution":
            from script_core.memory_resolution import allocation

            extra, case["sizes"] = allocation(len(times))
            assert all(sum(v) <= 1344 for v in case["sizes"].values())
        elif method == "detail":
            from script_core.memory_resolution import quality_replay

            extra, case["sizes"] = quality_replay(
                source / "frames" / f"{uid}.npy", seed
            )
            assert all(sum(v) <= 1344 for v in case["sizes"].values())
        case["arms"] = {"spread16": ref, **extra}
        stats[uid] = {}
        for arm, idx in case["arms"].items():
            assert (
                idx == sorted(set(idx))
                and (len(idx) == 16 if method == "events" else 0 < len(idx) <= 48)
                and 0 <= idx[0] <= idx[-1] < len(times)
            )
            stats[uid][arm] = hit([times[i] for i in idx], spans)
    out.mkdir(parents=True)
    (out / "frames").symlink_to(source / "frames", target_is_directory=True)
    (out / "meta").mkdir()
    for p in ["meta/data.jsonl", "pilot.json"]:
        shutil.copyfile(source / p, out / p)
    write(out / "cases.json", cases)
    write(
        out / "coverage.json",
        {
            "by_branch": stats,
            "pair_total": {
                k: sum(all(stats[i + "_" + b][k] for b in "AB") for i in ids)
                for k in plan["arms"]
            },
        },
    )
    plan.update(
        at=reader.now(),
        source=str(source),
        model=str(reader.MODEL_7B),
        lease_mib=pilot.LEASE,
        pairs=len(ids),
    )
    pilot.freeze(out, arms=plan["arms"], protocol=plan)
    print(read(out / "coverage.json")["pair_total"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, default=Path("workdirs/online-budget-20261213-r1")
    )
    parser.add_argument("--method", default="events")
    parser.add_argument("--gpu", choices=["02"])
    args = parser.parse_args()
    out = args.out.resolve()
    if args.cmd == "prepare":
        prepare(out, args.source.resolve(), args.method)
    elif args.cmd == "supervise":
        if args.gpu != "02":
            parser.error("Specify --gpu 02")
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = pilot.LEASE
        reader.supervise(out, list(args.gpu))
    elif args.cmd == "work":
        pilot.work(out, read(out / "protocol.json")["arms"])
    else:
        from script.report_memory_study import report

        report(out)


if __name__ == "__main__":
    main()
