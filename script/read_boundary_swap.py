"""Controlled one-second switch at fixed rank, holding 15 other images identical."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_read_timing import (
    ORDERS,
    contrast,
    exact,
    supported,
    tied,
    video_interval,
)
from script.read_local_replica import (
    BASE,
    HEADER,
    RecentKey8,
    evidence,
    freeze,
    read,
    reader,
    write,
)
from script_core.boundary_swap import positions
from script_core.sealed_index import decode

DESIGN = "6f8f40a330cfad896f950b5a593f76d89d52652acd4d55f04ede3411ff27c653"
PHASES = {"E30": 0, "M60": 30}


def construct(base):
    assert reader.sha(base / "design.json") == BASE
    verified = read(base / "verified.json")["records"]
    keys = {}
    for chunk, cfg in read(base / "plan.json").items():
        src = base / chunk / "gpu-32"
        reader.clean.verify(src)
        assert reader.sha(src / "design.json") == BASE
        assert read(src / "control/queue_status.json")["state"] == "complete"
        assert cfg["cases"] == read(src / "cases.json")
        for k, c in cfg["cases"].items():
            assert k not in keys
            keys[k] = (src / "shards/s0", c)
    seen = set()
    for part in sorted(base.glob("part-*")):
        reader.clean.verify(part)
        assert reader.sha(part / "design.json") == BASE
        tasks, images, pairs = {}, {}, {}
        for k, qs in read(part / "cases.json").items():
            d, c = keys[k]
            record = read(d / (k + ".json"))
            assert set(qs) == set(c["asks"]) == set(record["rows"])
            tasks[k] = {}
            images[k] = {}
            for u, q in qs.items():
                assert u not in seen and verified[u]["key"] == k
                seen.add(u)
                arms = {}
                pairs[u] = {}
                for phase, lag in PHASES.items():
                    n = record["rows"][u][phase]["n"]
                    assert n == c["asks"][u]["start"] + lag
                    path = d / k / f"{n}.bin"
                    assert reader.sha(path) == record["hashes"][path.name]
                    bank = RecentKey8.restore(path.read_bytes(), 32)
                    assert not bank.pending and bank.n == n
                    entries = list(bank.entries.values())[-32:]
                    times = [HEADER.unpack_from(v)[0] / 1000 for v in entries]
                    options = positions(times)
                    assert int(times[-1]) == n - 1
                    first = []
                    for name, ts in options.items():
                        arms[phase + "_" + name] = ts
                        for i, t in enumerate(ts):
                            v = bank.entries[int(t)]
                            stamp, size = HEADER.unpack_from(v)
                            assert stamp == round(t * 1000)
                            raw = v[8 : 8 + size]
                            assert images[k].setdefault(f"{stamp}.jpg", raw) == raw
                            if not i:
                                first.append(np.asarray(decode(raw), dtype=np.int16))
                    pairs[u][phase] = {
                        "n": n,
                        "distinct": int(not np.array_equal(*first)),
                        "mae": float(np.abs(first[1] - first[0]).mean()),
                    }
                tasks[k][u] = {"prompt": q["prompt"], "selections": arms}
        yield part, tasks, images, pairs
    assert len(seen) == 164 and seen == set(verified)


def prepare(root, base):
    assert reader.sha(root / "design.json") == DESIGN
    for part, tasks, images, pairs in construct(base):
        out = root / part.name
        out.mkdir()
        shutil.copyfile(part / "gate.json", out / "gate.json")
        (out / "gate.key8").symlink_to((part / "gate.key8").resolve())
        for key, files in images.items():
            d = out / "data" / key
            d.mkdir(parents=True)
            for fname, raw in files.items():
                (d / fname).write_bytes(raw)
        write(out / "pairs.json", pairs)
        write(out / "cases.json", tasks)
        p = read(part / "protocol.json")
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": p["model"],
                "questions": sum(map(len, tasks.values())),
                "base": str(base),
            },
        )
        freeze(out, design=DESIGN)
        print(
            part.name,
            len(pairs),
            {
                phase: sum(v[phase]["distinct"] for v in pairs.values())
                for phase in PHASES
            },
            flush=True,
        )


def stats(rows, terms):
    test = contrast(rows, terms)
    by_video = {}
    for r in rows:
        by_video.setdefault(r["key"], 0)
        by_video[r["key"]] += sum(r["ok"][a] * v for a, v in terms.items())
    assert exact(list(by_video.values())) == test["video_sign_flip_p"]
    result = {"ok": test, "by_video": by_video}
    for field in ("credit", "prob"):
        result[field] = video_interval(
            [r["key"] for r in rows],
            [sum(r[field][a] * w for a, w in terms.items()) for r in rows],
        )
    diffs = []
    for order in ORDERS:
        diffs.append(
            sum(
                w * ("ABCD"[next(i for i in order if i in r["ties"][a])] == r["answer"])
                for r in rows
                for a, w in terms.items()
            )
        )
    assert (
        diffs[0] == test["net"]
        and abs(np.mean(diffs) - result["credit"]["mean"] * len(rows)) < 1e-8
    )
    result["priority_range"] = [min(diffs), max(diffs)]
    return result


def summarize(rows):
    primary = stats(
        rows, {"E30_earlier": 1, "E30_later": -1, "M60_earlier": -1, "M60_later": 1}
    )
    comparisons = {}
    for phase in PHASES:
        a, b = phase + "_earlier", phase + "_later"
        out = stats(rows, {a: 1, b: -1})
        out.update(
            earlier=sum(r["ok"][a] for r in rows),
            later=sum(r["ok"][b] for r in rows),
            distinct=sum(r["pairs"][phase]["distinct"] for r in rows),
            changed=sum(r["ties"][a][0] != r["ties"][b][0] for r in rows),
        )
        comparisons[phase] = out
    return {
        "primary": primary,
        "meets_rule": supported(primary["ok"]),
        "comparisons": comparisons,
    }


def report(root):
    base = Path(read(root / "part-0/protocol.json")["base"])
    assert read(base / "answers_check.json")["complete"]
    old = {r["uid"]: r for r in read(base / "report.json")["rows"]}
    rows = []
    calls = 0
    for part, tasks, images, pairs in construct(base):
        out = root / part.name
        reader.clean.verify(out)
        assert reader.sha(out / "design.json") == DESIGN
        assert read(out / "control/queue_status.json")["state"] == "complete"
        assert tasks == read(out / "cases.json") and pairs == read(out / "pairs.json")
        d = out / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        assert read(d / "progress.json")["calls"] == 4 * len(pairs)
        calls += 4 * len(pairs)
        for k, qs in tasks.items():
            assert images[k] == {
                f.name: f.read_bytes() for f in (out / "data" / k).iterdir()
            }
            for u, q in qs.items():
                r = {
                    "uid": u,
                    "key": k,
                    "answer": old[u]["answer"],
                    "pairs": pairs[u],
                    "times": q["selections"],
                    "ok": {},
                    "ties": {},
                    "credit": {},
                    "prob": {},
                }
                scored = read(d / (u + ".json"))
                assert set(scored) == set(r["times"]) and len(scored) == 4
                hi = pairs[u]["E30"]["n"] - 30
                lo = hi - old[u]["width"]
                for a, v in scored.items():
                    seq = v["times"]
                    assert (
                        seq == r["times"][a] == sorted(set(seq))
                        and len(seq) == 16
                        and v["image_tokens"] == 1344
                    )
                    assert [j for j, t in enumerate(seq) if lo <= t < hi] == (
                        [0] if a == "E30_earlier" else []
                    )
                    z = evidence(v["raw"], r["answer"])
                    r["ties"][a] = tied(v["raw"])
                    r["ok"][a] = z["accuracy"]
                    r["credit"][a] = z["credit"]
                    r["prob"][a] = z["prob"]
                for phase in PHASES:
                    a, b = (r["times"][phase + "_" + x] for x in ("earlier", "later"))
                    assert a[1:] == b[1:] and int(b[0]) == int(a[0]) + 1
                rows.append(r)
    assert len(rows) == 164 and calls == 656
    data = summarize(rows)
    write(
        root / "report.json",
        {"at": reader.now(), "complete": True, "rows": rows, "calls": calls, **data},
    )
    print(data["primary"]["ok"], data["meets_rule"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a.out.resolve(), a.base.resolve())
    else:
        report(a.out.resolve())
