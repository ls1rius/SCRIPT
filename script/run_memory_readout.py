"""Test discounting recent-context or language priors using only the 16 retained frames."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_memory_study import pilot, read, reader, write
from script_core.online_retention import hit

ENTRY = "script/run_memory_readout.py"
ARMS = ["spread16", "last4", "first4", "question"]
WEIGHT = 0.75


def prepare(out, source):
    if out.exists():
        raise ValueError("Use a new root")
    cases = read(source / "cases.json")
    hashes = read(source / "frozen_hashes.json")
    for rel in ["meta/data.jsonl", "cases.json", "pilot.json"] + [
        f"frames/{uid}.npy" for uid in cases
    ]:
        if reader.sha(source / rel) != hashes[rel]:
            raise ValueError(rel)
    rows = {
        r["pair_id"]: r
        for r in map(json.loads, (source / "meta/data.jsonl").read_text().splitlines())
    }
    by_branch = {}
    for uid, c in cases.items():
        pair, b = uid.rsplit("_", 1)
        idx = c["arms"]["spread16"]
        c["arms"] = {
            "spread16": idx,
            "last4": idx[-4:],
            "first4": idx[:4],
            "question": [],
        }
        by_branch[uid] = {
            name: hit([c["times"][j] for j in ix], rows[pair]["evidence_intervals"][b])
            for name, ix in c["arms"].items()
        }
    out.mkdir(parents=True)
    (out / "frames").symlink_to(source / "frames", target_is_directory=True)
    (out / "meta").mkdir()
    (out / "meta/data.jsonl").symlink_to(source / "meta/data.jsonl")
    write(out / "cases.json", cases)
    ids = read(source / "pilot.json")
    write(out / "pilot.json", ids)
    write(out / "coverage.json", {"by_branch": by_branch})
    plan = {
        "at": reader.now(),
        "method": "within-bank-readout-v1",
        "arms": ARMS,
        "source": str(source),
        "weight": WEIGHT,
        "primary": ["last4", "baseline"],
        "controls": ["first4", "question"],
        "pairs": len(ids),
        "notes": "Score each answer independently with full 16 frame logits minus 0.75 times last four retained frames logits. Same memory, additional compute. Screen +5 pairs and better than question control. No other branch in scoring.",
    }
    pilot.freeze(out, arms=ARMS, protocol=plan)


def evaluate(out):
    import numpy as np
    from scipy.stats import binomtest

    ids = read(out / "pilot.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (out / "meta/data.jsonl").read_text().splitlines())
    }
    plan = read(out / "protocol.json")
    source = Path(plan["source"])
    weights = plan["weight"]
    predictions = {}
    for pair in ids:
        for b in "AB":
            uid = f"{pair}_{b}"
            row = read(out / "shards/s0" / f"{uid}.json")
            base = np.asarray(row["spread16"]["raw"])
            ref = read(source / "shards/s0" / f"{uid}.json")["spread16"]["raw"]
            assert (
                int(base.argmax()) == int(np.argmax(ref))
                and max(abs(base - ref)) < 0.05
            )
            predictions[uid] = {"baseline": "ABCDEF"[base.argmax()]}
            for k in ARMS[1:]:
                assert row[k]["image_tokens"] == (0 if k == "question" else 336)
                predictions[uid][k] = "ABCDEF"[
                    (base - weights * np.asarray(row[k]["raw"])).argmax()
                ]
    arms = ["baseline", *ARMS[1:]]
    good = {
        arm: {
            uid
            for uid, r in predictions.items()
            if r[arm] == labels[uid[:-2]]["answer_" + uid[-1].lower()]
        }
        for arm in arms
    }
    hits = {
        arm: {p for p in ids if all(p + "_" + b in g for b in "AB")}
        for arm, g in good.items()
    }
    metrics = {k: {"pairs": len(hits[k]), "branches": len(good[k])} for k in arms}
    comparisons = []
    for ref in ("baseline", "question", "first4"):
        a = len(hits["last4"] - hits[ref])
        b = len(hits[ref] - hits["last4"])
        comparisons.append(
            {
                "ref": ref,
                "gains": a,
                "losses": b,
                "net": a - b,
                "p": binomtest(a, a + b).pvalue if a + b else 1.0,
            }
        )
    write(out / "predictions.json", predictions)
    result = {
        "at": reader.now(),
        "pairs": len(ids),
        "metrics": metrics,
        "comparisons": comparisons,
        "screen": comparisons[0]["net"] >= 5 and comparisons[1]["net"] > 0,
        "complete": True,
    }
    write(out / "report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", choices=["02"])
    ap.add_argument("--source", type=Path)
    a = ap.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve())
    elif a.cmd == "work":
        pilot.work(root, ARMS)
    elif a.cmd == "supervise":
        if a.gpu != "02":
            ap.error("Specify --gpu 02")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = pilot.LEASE
        reader.supervise(root, list(a.gpu))
    else:
        evaluate(root)
