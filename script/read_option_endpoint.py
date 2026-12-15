"""Verify endpoint transfer, reuse identical archived inputs and score new ones."""

import argparse
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_prefix_delay import contrast, evidence, partitions
from script.run_equal_ties import tied
from script.run_option_endpoint import (
    DESIGN,
    Key8,
    freeze,
    read,
    reader,
    select,
    source,
    write,
)
from script_core.equal_bytes import SMALL
from script_core.order_cross import video_interval
from script_core.sealed_index import HEADER

ARMS = ("solo", "spread", "offset")


def build(root):
    gpu = root / "gpu"
    reader.clean.verify(gpu)
    assert reader.sha(gpu / "design.json") == reader.sha(root / "design.json") == DESIGN
    info = read(gpu / "protocol.json")
    base = Path(info["base"])
    q, s, parts = source(base, Path(info["pilot"]), Path(info["replica"]))
    assert q == read(gpu / "queries.json") and s == read(gpu / "options.json")
    tasks = {}
    known = {}
    records = {}
    labels = {}
    for part in sorted(set(parts.values())):
        labels.update(
            read(Path(read(part / "protocol.json")["old"]) / "evaluation.json")
        )
        for key, qs in read(part / "queries.json").items():
            if key not in q:
                continue
            assert parts[key] == part and (gpu / "banks" / key).samefile(
                part / "banks" / key
            )
            bank = Key8.restore((gpu / "banks" / key).read_bytes())
            item = read(gpu / "shards/s0" / (key + ".json"))
            assert {u: r["selections"]["key8"] for u, r in qs.items()} == item["batch"]
            assert set(item["rows"]) == set(s[key])
            for uid, row in item["rows"].items():
                times = select(bank.times(), row["scores"])
                assert row["chosen"] == times and labels[uid]["video"] == key
                anchor = read(part / "shards/s0" / (uid + ".json"))["key8"]
                assert (
                    anchor["times"] == item["batch"][uid]
                    and anchor["image_tokens"] == 1344
                )
                known[uid] = anchor
                new = {a: t for a, t in times.items() if t != anchor["times"]}
                tasks.setdefault(key, {})[uid] = {
                    "prompt": qs[uid]["prompt"],
                    "selections": new,
                }
                records[uid] = times
    assert (
        len(records) == 583 and sum(bool(labels[u]["bounds"]) for u in records) == 580
    )
    groups = partitions({k: {"early": v} for k, v in tasks.items()})
    return groups, tasks, known, records, labels


def images(root, k, qs):
    bank = Key8.restore((root / "gpu/banks" / k).read_bytes())
    pos = {t: i for i, t in enumerate(bank.times())}
    for t in sorted(
        {t for q in qs.values() for seq in q["selections"].values() for t in seq}
    ):
        start = 4 + pos[t] * SMALL
        stamp, size = HEADER.unpack_from(bank.storage, start)
        assert stamp == round(t * 1000)
        yield str(stamp) + ".jpg", bank.storage[start + 8 : start + 8 + size]


def prepare(root):
    parts, tasks, known, _, _ = build(root)
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        out.mkdir()
        for k in keys:
            d = out / "data" / k
            d.mkdir(parents=True)
            for name, v in images(root, k, tasks[k]):
                (d / name).write_bytes(v)
        uid = next(iter(tasks[keys[0]]))
        (out / "gate.key8").symlink_to(root / "gpu/banks" / keys[0])
        write(
            out / "gate.json",
            {
                "key": keys[0],
                "uid": uid,
                "times": known[uid]["times"],
                "raw": known[uid]["raw"],
            },
        )
        write(out / "cases.json", {k: tasks[k] for k in keys})
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": str(reader.MODEL_7B),
                "questions": sum(len(tasks[k]) for k in keys),
            },
        )
        freeze(out, design=DESIGN)
    print(
        "verified",
        len(known),
        "queries, new inputs",
        sum(len(q["selections"]) for v in tasks.values() for q in v.values()),
    )


def report(root):
    parts, tasks, known, records, labels = build(root)
    calls = reused = 0
    rows = []
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        reader.clean.verify(out)
        assert read(out / "cases.json") == {k: tasks[k] for k in keys}
        assert read(out / "control/queue_status.json")["state"] == "complete"
        folder = out / "shards/s0"
        assert read(folder / "gate.json")["delta"] <= 0.05
        total = 0
        for k in keys:
            assert dict(images(root, k, tasks[k])) == {
                p.name: p.read_bytes() for p in (out / "data" / k).iterdir()
            }
            for u, q in tasks[k].items():
                new = read(folder / (u + ".json"))
                assert set(new) == set(q["selections"])
                total += len({tuple(x) for x in q["selections"].values()})
                label = labels[u]
                row = {
                    "key": k,
                    "uid": u,
                    "hits": {},
                    "ok": {},
                    "credit": {},
                    "ties": {},
                    "answer": label["answer"],
                }
                for a, times in records[u].items():
                    val = new.get(a, known[u])
                    assert val["times"] == times and val["image_tokens"] == 1344
                    reused += int(a not in new)
                    e = evidence(val["raw"], label["answer"])
                    row["ok"][a] = e["accuracy"]
                    row["credit"][a] = e["credit"]
                    row["ties"][a] = tied(val["raw"])
                    if label["bounds"]:
                        lo, hi = label["bounds"]
                        row["hits"][a] = int(any(lo <= t < hi for t in times))
                rows.append(row)
        assert total == read(folder / "progress.json")["calls"]
        calls += total
    metrics = {}
    for b in ("solo", "offset"):
        terms = {"spread": 1, b: -1}
        diff = contrast(rows, terms)
        hit = contrast(
            [{"key": r["key"], "ok": r["hits"]} for r in rows if r["hits"]], terms
        )
        credit = video_interval(
            [r["key"] for r in rows],
            [r["credit"]["spread"] - r["credit"][b] for r in rows],
        )
        deltas = []
        for order in permutations(range(4)):
            count = {
                a: sum(
                    "ABCD"[next(i for i in order if i in r["ties"][a])] == r["answer"]
                    for r in rows
                )
                for a in terms
            }
            deltas.append(count["spread"] - count[b])
        assert (
            abs(np.mean(deltas) - len(rows) * credit["mean"]) < 1e-7
            and deltas[0] == diff["net"]
        )
        metrics[b] = {
            "qa": diff,
            "hit": hit,
            "credit": credit,
            "priority_range": [min(deltas), max(deltas)],
        }
    totals = {
        f: {a: sum(r[f][a] for r in rows if r[f]) for a in ARMS}
        for f in ("ok", "hits", "credit")
    }
    assert len(rows) == 583 and len({r["key"] for r in rows}) == 43
    print(totals, metrics["solo"]["qa"], calls, reused)
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "totals": totals,
            "metrics": metrics,
            "calls": calls,
            "reused": reused,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "report"])
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    (prepare if a.cmd == "prepare" else report)(a.out.resolve())
