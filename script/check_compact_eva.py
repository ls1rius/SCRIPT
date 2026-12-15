"""Reconstruct all assignments independently and verify each completed QA prefix."""

import argparse
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_compact_eva import ARMS, read, reader, source, write


def reconstruct(root):
    old = source(root)
    tables = []
    for i in range(3):
        qdir = root / f"qa-{i}"
        ref = old / f"part-{i}"
        reader.clean.verify(qdir)
        reader.clean.verify(ref)
        cases = read(qdir / "queries.json")
        gold = read(ref / "evaluation.json")
        stems = read(ref / "queries.json")
        table = []
        for key, group in cases.items():
            assert reader.sha(qdir / "banks" / key) == reader.sha(
                ref / "data" / (key + ".small")
            )
            users = sorted(
                group,
                key=lambda u: hashlib.sha256(
                    f"lv-rotate-v1/{key}/{u}".encode()
                ).hexdigest(),
            )
            assert len(users) > 1
            for tag in ("clip", "eva"):
                z = read(root / "encoder/shards/s0" / (key + "." + tag + ".json"))
                assert set(users) == set(z["uids"]) and len(z["uids"]) == len(users)
                top = {}
                for u, v in zip(z["uids"], z["scores"], strict=True):
                    order = np.lexsort((z["times"], -np.asarray(v)))[:16]
                    top[u] = sorted(z["times"][j] for j in order)
                    assert group[u]["views"][tag] == top[u]
                for j, u in enumerate(users):
                    assert (
                        group[u]["views"]["rot_" + tag]
                        == top[users[(j + 1) % len(users)]]
                    )
            for u, q in group.items():
                assert (
                    stems[key][u]["prompt"] == q["prompt"] and gold[u]["video"] == key
                )
                original = read(ref / "shards/s0" / (u + ".json"))["compact"]
                assert original["times"] == q["views"]["clip"]
                table.append((u, q["views"], original, gold[u]["answer"]))
        assert len(table) == len(gold)
        tables.append((qdir, table))
    assert (
        len({r[0] for _, t in tables for r in t})
        == sum(len(t) for _, t in tables)
        == 1274
    )
    return tables


def check(root, watch):
    tables = reconstruct(root)
    done = [0] * len(tables)
    totals = Counter()
    inputs = 0
    state = None
    started = None
    while True:
        for i, (d, table) in enumerate(tables):
            state = read(d / "control/queue_status.json")["state"]
            if state == "failed":
                raise RuntimeError(str(d))
            f = d / "shards/s0"
            n = (
                read(f / "progress.json")["completed"]
                if (f / "progress.json").exists()
                else 0
            )
            assert done[i] <= n <= len(table)
            for j in range(done[i], n):
                u, views, prev, y = table[j]
                z = read(f / (u + ".json"))
                assert set(z) == set(ARMS if j == 0 else ARMS[1:])
                if j == 0:
                    assert np.allclose(z["clip"]["raw"], prev["raw"], rtol=0, atol=0.05)
                inputs += len(z)
                z["clip"] = prev
                for m, x in z.items():
                    assert x["times"] == views[m] and x["image_tokens"] == 1344
                    assert len(x["raw"]) == 4 and np.isfinite(x["raw"]).all()
                    totals[m] += int("ABCD"[np.argmax(x["raw"])] == y)
            done[i] = n
        complete = (root / "report.json").is_file()
        if complete:
            # A final report can become visible during the last pass.
            if sum(done) < 1274:
                continue
            result = read(root / "report.json")["qa"]
            assert inputs == 3825 and result["totals"] == dict(totals)
            gain = totals["eva"] - totals["clip"]
            assert gain == result["tests"]["direct"]["net"]
            assert (
                gain - totals["rot_eva"] + totals["rot_clip"]
                == result["tests"]["interaction"]["net"]
            )
        out = {
            "at": reader.now(),
            "verified_questions": done,
            "new_calls": inputs,
            "lists_checked": 1274 * 4,
            "matched_final": complete,
        }
        write(root / ("checked.json" if complete else "checked_progress.json"), out)
        if complete or not watch:
            print(out)
            return
        if sum(done) == 1274:
            started = started or time.monotonic()
            if time.monotonic() - started > 300:
                raise RuntimeError("QA finished but no final report after five minutes")
        time.sleep(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    check(a.out.resolve(), a.watch)
