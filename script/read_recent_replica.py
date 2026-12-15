"""Verify three query delays and perform the prespecified video-level replication test."""

import argparse
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_switches import tabulate
from script.read_recent_video import (
    audit,
    contrast,
    evidence,
    partitions,
    video_interval,
)
from script.run_equal_ties import tied
from script.run_recent_replica import (
    CHUNKS,
    DESIGN,
    PHASES,
    describe,
    freeze,
    read,
    reader,
    write,
)


def build(root, prior):
    assert reader.sha(root / "design.json") == DESIGN
    plans = read(root / "plan.json")
    captures = read(root / "captures.json")
    assert set(plans) == set(CHUNKS) and len(captures) == 28
    assert len({r["key"] for r in captures}) == 28
    excluded = set()
    source = None
    tasks, images, saved, records, gold, banks = {}, {}, {}, {}, {}, {}
    videos = set()
    for name, (n, n_frames, n_questions) in CHUNKS.items():
        chunk = root / name
        src = Path(plans[name]["src"])
        base, refs, cases = describe(name, src)
        if name == "010":
            excluded = {
                v["key"] for v in read(base / "captures.json") if v["batch"] == "011"
            }
            assert len(excluded) == 12
        assert (
            cases == plans[name]["cases"]
            and len(cases) == n
            and not set(cases) & (videos | excluded)
        )
        videos.update(cases)
        for w in (8, 32):
            folder = chunk / f"gpu-{w}"
            assert read(folder / "cases.json") == cases
            assert read(folder / "protocol.json")["phases"] == dict(PHASES)
            for k, c in cases.items():
                rec = read(folder / "shards/s0" / (k + ".json"))
                times = {
                    v["start"] + d for v in c["asks"].values() for _, d in PHASES
                } | {c["n"]}
                assert set(rec["hashes"]) == {f"{t}.bin" for t in times}
        assert [r for r in captures if r["key"] in cases] == read(
            chunk / "captures.json"
        )
        assert sum(r["accepted"] for r in refs) == sum(
            r["verified"] for r in read(chunk / "captures.json")
        )
        group = prior["replica" if name == "010" else "pilot"]
        _, t, im, sv, rr, g, cost, origin = audit(
            chunk,
            group,
            design=DESIGN,
            phases=PHASES,
            n_questions=n_questions,
            n_frames=n_frames,
            tapes=root,
        )
        assert source is None or source == origin
        source = origin
        assert not set(rr) & set(records) and set(t) == {
            k for k, c in cases.items() if c["asks"]
        }
        for dest, update in [(tasks, t), (images, im), (saved, sv), (records, rr)]:
            dest.update(update)
        gold.update({u: g[u] for u in rr})
        banks[name] = {str(w): v for w, v in cost.items()}
    assert (
        len(videos) == 28
        and len(tasks) == 27
        and len(records) == 164
        and set(records) == set(gold)
    )
    assert all(len(v["times"]) == 8 for v in records.values())
    groups = partitions({k: {"early": qs} for k, qs in tasks.items()})
    return groups, tasks, images, saved, records, gold, banks, source


def prepare(root, prior):
    parts, tasks, images, _, records, _, banks, source = build(root, prior)
    archive = Path(read(source / "protocol.json")["key8"])
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        out.mkdir()
        for k in keys:
            folder = out / "data" / k
            folder.mkdir(parents=True)
            for name, raw in images[k].items():
                (folder / name).write_bytes(raw)
        uid = next(iter(tasks[keys[0]]))
        (path,) = archive.glob(f"part-*/shards/s0/{uid}.json")
        g = read(path)["key8"]
        (out / "gate.key8").symlink_to(source / "data" / (keys[0] + ".key8"))
        write(
            out / "gate.json",
            {"uid": uid, "key": keys[0], "times": g["times"], "raw": g["raw"]},
        )
        write(out / "cases.json", {k: tasks[k] for k in keys})
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": str(reader.MODEL_7B),
                "questions": sum(len(tasks[k]) for k in keys),
                "prior": {k: str(v) for k, v in prior.items()},
            },
        )
        freeze(out, design=DESIGN)
    write(root / "verified.json", {"banks": banks, "records": records})
    print("verified", len(tasks), len(records), banks)


def supported(result):
    return bool(
        result["net"] > 0
        and result["ci_pp"][0] > 0
        and result["video_sign_flip_p"] < 0.05
    )


def summarize(rows):
    metrics = {}
    for phase, _ in PHASES:
        for control in ("W8",) if phase == "M60" else ("W8", "W0"):
            a, b = phase + "_W32", phase + "_" + control
            stats = {
                f: contrast(
                    [{"key": r["key"], "ok": r[f]} for r in rows], {a: 1, b: -1}
                )
                for f in ("ok", "stored", "hits")
            }
            stats["credit"] = video_interval(
                [r["key"] for r in rows],
                [r["credit"][a] - r["credit"][b] for r in rows],
            )
            deltas = []
            for order in permutations(range(4)):
                counts = [
                    sum(
                        "ABCD"[next(i for i in order if i in r["ties"][k])]
                        == r["answer"]
                        for r in rows
                    )
                    for k in (a, b)
                ]
                deltas.append(counts[0] - counts[1])
            assert (
                deltas[0] == stats["ok"]["net"]
                and abs(np.mean(deltas) - len(rows) * stats["credit"]["mean"]) < 1e-8
            )
            stats["priority_range"] = [min(deltas), max(deltas)]
            stats["hit_groups"] = tabulate(rows, b, a)
            new = [r for r in rows if r["stored"][a] and not r["stored"][b]]
            stats["newly_stored"] = {
                "n": len(new),
                "read": sum(r["hits"][a] for r in new),
                "net": sum(r["ok"][a] - r["ok"][b] for r in new),
            }
            metrics[a + "_vs_" + control] = stats
    interaction = contrast(
        rows, {"E30_W32": 1, "E30_W8": -1, "M60_W32": -1, "M60_W8": 1}
    )
    bins = {}
    for lo, hi in ((1, 1), (2, 5), (6, 15), (16, 60)):
        sub = [r for r in rows if lo <= r["width"] <= hi]
        bins[str(lo) + "-" + str(hi)] = {
            "n": len(sub),
            "net": sum(r["ok"]["E30_W32"] - r["ok"]["E30_W8"] for r in sub),
        }
    primary = metrics["E30_W32_vs_W8"]["ok"]
    totals = {
        f: {a: sum(r[f][a] for r in rows) for a in rows[0][f]}
        for f in ("ok", "stored", "hits", "credit")
    }
    return {
        "totals": totals,
        "metrics": metrics,
        "primary": primary,
        "supported": supported(primary),
        "early_minus_60": interaction,
        "width": bins,
    }


def report(root):
    prior = {
        k: Path(v) for k, v in read(root / "part-0/protocol.json")["prior"].items()
    }
    groups, tasks, images, saved, records, gold, banks, _ = build(root, prior)
    assert read(root / "verified.json") == {"banks": banks, "records": records}
    rows = []
    calls = 0
    for j, keys in enumerate(groups):
        out = root / f"part-{j}"
        reader.clean.verify(out)
        assert (
            reader.sha(out / "design.json") == DESIGN
            and read(out / "control/queue_status.json")["state"] == "complete"
        )
        assert read(out / "cases.json") == {k: tasks[k] for k in keys}
        d = out / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        total = 0
        for k in keys:
            assert images[k] == {
                p.name: p.read_bytes() for p in (out / "data" / k).iterdir()
            }
            for u, q in tasks[k].items():
                new = read(d / (u + ".json"))
                assert set(new) == set(q["selections"]) and len(new) == 6
                total += len({tuple(v["times"]) for v in new.values()})
                scores = {**new, **saved[u]}
                r = records[u]
                lo, hi = gold[u]["bounds"]
                r.update(
                    {
                        "width": hi - lo,
                        "answer": gold[u]["answer"],
                        "ok": {},
                        "credit": {},
                        "ties": {},
                    }
                )
                seen = {}
                for a, times in r["times"].items():
                    z = scores[a]
                    assert (
                        z["times"] == times
                        and z["image_tokens"] == 1344
                        and z["raw"] == seen.setdefault(tuple(times), z["raw"])
                    )
                    e = evidence(z["raw"], r["answer"])
                    r["ok"][a] = e["accuracy"]
                    r["credit"][a] = e["credit"]
                    r["ties"][a] = tied(z["raw"])
                rows.append(r)
        assert total == read(d / "progress.json")["calls"]
        calls += total
    assert len(rows) == 164 and len({r["key"] for r in rows}) == 27
    result = summarize(rows)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "calls": calls,
            "banks": banks,
            "rows": rows,
            **result,
        },
    )
    print(result["primary"], result["supported"], result["totals"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "report"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--replica", type=Path)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(
            a.out.resolve(),
            {"pilot": a.pilot.resolve(), "replica": a.replica.resolve()},
        )
    else:
        report(a.out.resolve())
