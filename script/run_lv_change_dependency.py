"""Matched online writes. The independent transition audit runs only after sealing."""

from pathlib import Path
import sys, time, hashlib
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mixed import inputs as base, read, write, reader, tape, Mixed
from script_core.lv_change_pairs import (
    Paired as Anchor,
    FULL,
    PAIRS,
    change,
    encode,
    fit,
    LARGE,
    HEADER,
    SIZE,
)
from script.report_lv_transition import transitions

from script_core.lv_change_dependency import Dependency as Paired, ARMS
from script_core.online_retention import spread
from script.run_lv_change_evict import inputs as original
from collections import Counter, defaultdict

DESIGN = "c9b9f310ebda46824e0b01c5427ec492603092ac9fe22a438b82530183953ef2"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    prev = ROOT / cfg["source"]
    for key, file in [
        ("sha", "report"),
        ("seal", "sealed"),
        ("prior_failure", "recent_loss"),
    ]:
        assert reader.sha(prev / (file + ".json")) == cfg[key]
    assert reader.sha(prev / "metrics.json") == read(prev / "sealed.json")["sha"]
    return original(prev)


def independent(events, first, a, history):
    groups = defaultdict(list)
    for field, i, x, y, _ in events:
        groups[i].append((field, x, y))
    assert len(history) == len(groups)
    retained = []
    known = []
    starts = {}
    diffs = Counter()
    for j, ((i, group), expected) in enumerate(
        zip(groups.items(), history, strict=True)
    ):
        known.extend((i, x, y) for _, x, y in group)
        candidates = [max(x) for _, x, _ in group]
        starts[i] = (
            max(candidates, key=lambda k: sum(k in x for _, x, _ in group))
            if a in "MJ"
            else candidates[0]
        )
        diffs["new_left"] += int(starts[i] != first[i])
        retained.append(i)
        base = set(spread(i + 1, FULL))
        tail = list(starts)[-5:]
        recent = [(t, x, y) for t in tail for _, x, y in groups[t]]

        def sites(times, left):
            return base.union(times, (left[t] for t in times))

        if len(retained) > PAIRS:

            def cost(t):
                keep = [k for k in retained if k != t]
                mask = sites(keep, starts)
                gaps = np.diff([-1] + keep)

                def missing(seq):
                    return sum(
                        x.isdisjoint(mask) or y.isdisjoint(mask) for _, x, y in seq
                    )

                return (
                    missing(recent) if a in "PJ" else 0,
                    missing(known),
                    int(gaps @ gaps),
                    t,
                )

            retained.remove(min(retained[:6], key=cost))
        assert tuple(retained) == expected, (a, i, retained, expected)
        current = sites(retained, starts)
        fifo = sites(list(starts)[-10:], first)
        for t, x, y in recent:
            u = bool(fifo & x and fifo & y)
            v = bool(current & x and current & y)
            diffs["count"] += 1
            diffs["loss"] += int(u and not v)
            diffs["gain"] += int(v and not u)
            diffs["missing"] += int(not v)
    return starts, dict(diffs)


def replay(args):
    root, mix, dense, journal, k, ref, sha, prior = args
    path = dense / "gpu/shards/s0" / (k + ".npz")
    src = dense / "gpu/tapes" / k
    assert reader.sha(path) == ref["input"] and reader.sha(src) == sha
    book = (journal / "codebook.bin").read_bytes()
    out = {a: Paired(k, book, a) for a in ARMS}
    mat = out["E"].matrix()
    with np.load(path) as z:
        ts, x = z["ts"], z["keys"]
    fingerprints = []
    history = {a: [] for a in ARMS}
    timers = dict.fromkeys(ARMS, 0.0)
    codec = 0.0
    resumes = 0
    start = time.process_time()
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            tick = time.process_time()
            small = encode(p, x[i], i)
            big = (
                fit(p, LARGE).ljust(LARGE, b"\0") + x[i].tobytes()
                if change(i, FULL) is not None
                else None
            )
            codec += time.process_time() - tick
            fingerprints.append(hashlib.sha256(small).digest())
            for a, s in out.items():
                t = time.process_time()
                s.push(p, x[i], mat, small=small, large=big)
                timers[a] += time.process_time() - t
                if s.info[2] > len(history[a]):
                    history[a].append(
                        tuple(
                            sorted(s.ordinal(j) for j in range(FULL + 1, s.used(), 2))
                        )
                    )
                if i % 509 == 177:
                    out[a] = Paired.restore(s.encode())
                    resumes += 1
    for s in out.values():
        s.close()
    cpu = time.process_time() - start
    assert reader.sha(mix / "states" / k) == prior
    anchor = Mixed.restore((mix / "states" / k).read_bytes())
    assert len(ts) == len(fingerprints) == anchor.header[2]
    events = sorted(transitions(anchor), key=lambda e: e[1])
    first = {}
    for field, i, old, _, _ in events:
        first.setdefault(i, max(old))
    ids = list(first)
    prevroot = ROOT / read(root / "design.json")["source"]
    cp = ROOT / read(prevroot / "design.json")["source"]
    audits = {}
    oldpath = cp / "states" / (k + "_H")
    assert reader.sha(oldpath) == read(cp / "metrics.json")[k]["sha"]["H"]
    fifo = Anchor.restore(oldpath.read_bytes())
    hashes = {"H": reader.sha(oldpath)}
    assert len(set(s.info for s in out.values())) == 1
    for a, s in out.items():
        path = root / "states" / (k + "_" + a)
        path.write_bytes(s.encode())
        hashes[a] = reader.sha(path)
        obj = Paired.restore(path.read_bytes())
        assert obj.log[4:] == anchor.log[4:] and obj.info[2] == len(ids)
        for j in range(FULL):
            assert obj.slot(j) == anchor.slot(j)
        assert obj.info == fifo.info and obj.rule == a
        starts, audits[a] = independent(events, first, a, history[a])
        if a == "E":
            prev = prevroot / "states" / (k + "_E")
            assert reader.sha(prev) == read(prevroot / "metrics.json")[k]["sha"]["E"]
            assert obj.encode()[4:] == prev.read_bytes()[4:]
        for j in range(min(PAIRS, len(ids))):
            i = obj.ordinal(FULL + 2 * j + 1)
            prev = starts[i]
            for slot, v in enumerate((prev, i), FULL + 2 * (j % PAIRS)):
                assert (
                    obj.ordinal(slot) == v
                    and hashlib.sha256(obj.slot(slot)).digest() == fingerprints[v]
                )
    _, w, pairs, confirm = out["E"].info
    return k, dict(
        sha=hashes,
        cpu=cpu,
        codec=codec,
        timers=timers,
        audits=audits,
        resumes=resumes,
        n=len(ts),
        events=len(events),
        pairs=pairs,
        full=w,
        confirm=confirm,
    )


def run(root):
    mix, dense, journal = inputs(root)
    proto = read(dense / "gpu/protocol.json")["streams"]
    prior = read(mix / "metrics.json")
    jobs = [
        (root, mix, dense, journal, k, v, proto[k]["sha"], prior[k]["sha"])
        for k, v in read(journal / "metrics.json").items()
    ]
    (root / "states").mkdir()
    rows = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            rows[k] = v
            write(root / "progress.json", dict(completed=len(rows), at=reader.now()))
    totals = {
        a: sum(r[a] for r in rows.values())
        for a in v
        if a not in ("sha", "timers", "audits")
    }
    assert (
        len(rows) == 83
        and totals["n"] == 340416
        and totals["pairs"] == 6535
        and totals["events"] == 6866
    )
    write(root / "metrics.json", rows)
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            size=SIZE,
            sha=reader.sha(root / "metrics.json"),
            totals=totals,
            checks={
                a: dict(
                    sum((Counter(r["audits"][a]) for r in rows.values()), Counter())
                )
                for a in ARMS
            },
            updates={a: sum(r["timers"][a] for r in rows.values()) for a in ARMS},
        ),
    )
    print(totals)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
