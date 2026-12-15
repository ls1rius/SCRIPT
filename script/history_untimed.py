"""Repeat the fixed-endpoints order contrast with no clock and no order claim."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_readers import difference
from script.history_endpoints import orders
from script.run_history_reader import pilot, reader, write
from script.run_online_pilot import read

BASE = ["spread16", "first8", "middle_rev"]
NEW = ["plain", "plain_middle_rev"]


def prepare(source, out):
    plan = read(source / "protocol.json")
    if (
        plan["method"] != "history-endpoints-v1"
        or not read(source / "report.json")["complete"]
        or out.exists()
    ):
        raise ValueError(source)
    hashes = read(source / "frozen_hashes.json")
    cases = read(source / "cases.json")
    for rel in [
        "pilot.json",
        "cases.json",
        "protocol.json",
        "coverage.json",
        "meta/data.jsonl",
    ] + [f"frames/{k}.npy" for k in cases]:
        assert reader.sha(source / rel) == hashes[rel]
    coverage = read(source / "coverage.json")
    for uid, c in cases.items():
        old = read(source / "shards/s0" / f"{uid}.json")
        arms = {k: c["arms"][k] for k in BASE}
        arms.update(plain=arms["first8"], plain_middle_rev=arms["middle_rev"])
        assert orders(arms["plain"])["middle_rev"] == arms["plain_middle_rev"]
        c.update(
            arms=arms,
            untimed=NEW,
            archived={k: old[k] for k in BASE},
            clock={k: sorted(v) for k, v in arms.items()},
        )
        coverage["by_branch"][uid] = {
            k: coverage["by_branch"][uid]["spread16" if k == "spread16" else "first8"]
            for k in arms
        }
    coverage["pair_total"] = {
        k: coverage["pair_total"]["spread16" if k == "spread16" else "first8"]
        for k in arms
    }
    out.mkdir(parents=True)
    (out / "frames").symlink_to(source / "frames", target_is_directory=True)
    (out / "meta").mkdir()
    for rel in ["pilot.json", "meta/data.jsonl"]:
        shutil.copyfile(source / rel, out / rel)
    write(out / "cases.json", cases)
    write(out / "coverage.json", coverage)
    protocol = {
        "method": "history-untimed-v1",
        "at": reader.now(),
        "model": plan["model"],
        "large": False,
        "compare_anchor": True,
        "source": str(source),
        "pairs": plan["pairs"],
        "arms": BASE + NEW,
        "primary": [NEW],
        "secondary": [["first8", "plain"], ["middle_rev", "plain_middle_rev"]],
        "notes": "Post-hoc 7B same 209 pairs. Primary pooled paired exact two-sided p < .05 and positive net for natural vs interior-reversed, with endpoint RGB held fixed. No clock, no explicit chronological assertion. Original questions, labels and system prompt. Also estimate interaction with the earlier time-tagged contrast. A joint prompt change cannot isolate the numeric clock.",
    }
    pilot.freeze(out, arms=BASE + NEW, protocol=protocol)


def collect(root):
    plan = read(root / "protocol.json")
    assert (
        plan["method"] == "history-untimed-v1"
        and read(root / "report.json")["complete"]
    )
    cases = read(root / "cases.json")
    ids = read(root / "pilot.json")
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    hits = []
    for i in ids:
        correct = np.ones(4, dtype=bool)
        for b in "AB":
            uid = i + "_" + b
            c = cases[uid]
            s = read(root / "shards/s0" / f"{uid}.json")
            old = read(Path(plan["source"]) / "shards/s0" / f"{uid}.json")
            for k in BASE:
                assert np.argmax(old[k]["raw"]) == np.argmax(s[k]["raw"])
                assert np.allclose(old[k]["raw"], s[k]["raw"], atol=0.05, rtol=0)
            assert (
                c["untimed"] == NEW
                and s["plain"]["tokens"]
                == s["plain_middle_rev"]["tokens"]
                < s["first8"]["tokens"]
            )
            assert orders(c["arms"]["first8"])["middle_rev"] == c["arms"]["middle_rev"]
            for orig, plain in zip(BASE[1:], NEW):
                assert (
                    c["arms"][orig] == c["arms"][plain]
                    and s[plain]["image_tokens"] == s[orig]["image_tokens"] == 672
                )
            correct &= [
                "ABCDEF"[np.argmax(s[k]["raw"])] == labels[i]["answer_" + b.lower()]
                for k in BASE[1:] + NEW
            ]
        hits.append(correct)
    return ids, np.array(hits, dtype=int)


def analyze(root):
    a, x = collect(root / "dev")
    b, y = collect(root / "replica")
    assert not set(a) & set(b) and (len(a), len(b)) == (120, 89)
    rng = np.random.default_rng(1213)
    draws = np.concatenate(
        [
            rng.integers(120, size=(20000, 120)),
            rng.integers(120, 209, size=(20000, 89)),
        ],
        axis=1,
    )
    hits = np.concatenate([x, y])
    orig, mid, natural, rev = hits.T
    result = {
        "counts": dict(zip(BASE[1:] + NEW, hits.sum(axis=0).tolist())),
        "untimed": difference(natural - rev, draws),
        "timed": difference(orig - mid, draws),
        "interaction": difference(natural - rev - orig + mid, draws),
    }
    write(root / "analysis.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "analyze"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a.source.resolve(), a.out.resolve())
    else:
        analyze(a.out)
