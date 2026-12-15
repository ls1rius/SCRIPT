"""Check every 2Hz decision against recomputation and score both phases."""

from pathlib import Path
import sys, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_phase import (
    origin,
    read,
    write,
    reader,
    Ledger,
    Phase,
    ARMS,
    DESIGN,
)
from script.run_twin_victim import metadata
from script_core.twin_phase import YUV, SIZE
from script.report_twin_ledger import paired, normalized
from script.check_twin_boundary import covers


def check(root, k, p, rec, ledger):
    seq = list(range(p, ledger.n, 2))
    assert len(seq) == rec["n"]
    codes = np.unpackbits(
        np.array([np.frombuffer(ledger.at(i)[4], np.uint8) for i in seq]), axis=1
    )
    delta = np.count_nonzero(codes[1:] != codes[:-1], axis=1)
    keep = {a: [] for a in ARMS}
    states = {a: Phase(a) for a in ARMS}
    fake = bytes(YUV)
    accepted = copies = 0
    for i, j in enumerate(seq):
        row = ledger.at(j)
        for obj in states.values():
            obj.push(row[1], fake, row[4])
        if i == len(seq) - 1:
            for obj in states.values():
                obj.close()
        if not i or (i % 2 and i != len(seq) - 1):
            continue
        g = (i - 1) // 2
        start = g * 2
        idx = start + int(delta[start:i].argmax())
        copies += 1 + int(idx != start)
        admit = True
        if g >= 8:
            weak = min(keep["P"], key=lambda x: (delta[x], -x))
            admit = delta[idx] > delta[weak]
            if admit:
                keep["P"].remove(weak)
                gaps = np.diff([0] + keep["T"] + [idx])
                costs = gaps[:-1] * gaps[1:]
                keep["T"].pop(7 - int(costs[::-1].argmin()))
                keep["R"].pop(
                    hashlib.sha256(f"victim-v1/{g}".encode()).digest()[-1] % 8
                )
        if admit:
            accepted += 1
            for a in ARMS:
                keep[a].append(idx)
        for a, obj in states.items():
            assert sorted(obj.info(t)[0] for t in range(min(8, g + 1))) == keep[a]
            assert obj.header[3:6] == (g + 1, accepted, copies)
    assert (rec["groups"], rec["writes"], rec["copies"]) == (g + 1, accepted, copies)
    times = {}
    for a in ARMS:
        f = root / "states" / f"{k}_{p}{a}.bin"
        assert reader.sha(f) == rec["sha"][a]
        obj = Phase.restore(f.read_bytes())
        assert obj.header == states[a].header and obj.shadow == states[a].shadow
        assert [m for m, b in obj.read()] == [m for m, b in states[a].read()]
        times[a] = [m[1] for m, b in obj.read()]
    return times


def main(root):
    edge, src = origin(root)
    rec = read(root / "records.json")
    meta = metadata(src)
    hashes = read(src / "gpu/shards/s0/hashes.json")
    tables = {}
    for k, v in rec.items():
        path = src / "gpu/shards/s0" / (k + ".bin")
        assert reader.sha(path) == hashes[k]
        ledger = Ledger(path.read_bytes())
        tables[k] = [check(root, k, p, r, ledger) for p, r in enumerate(v["phases"])]
    assert len(tables) == 284
    rows = []
    for u, q in meta.items():
        ev = q["evidence_intervals"]
        if not ev:
            continue
        for p in (0, 1):
            branches = {
                b: {a: covers(t, ev[b]) for a, t in tables[u + "_" + b][p].items()}
                for b in "AB"
            }
            rows.append(
                dict(
                    uid=u,
                    task=q["task"],
                    phase=p,
                    stem=normalized(q),
                    branches=branches,
                    **{a: sum(v[a] for v in branches.values()) / 2 for a in ARMS},
                )
            )
    stats = {}
    passed = True
    for task in ["HSR", "EOR"]:
        stats[task] = []
        for p in (0, 1):
            data = [r for r in rows if r["task"] == task and r["phase"] == p]
            assert len(data) == (68 if task == "HSR" else 55)
            totals = {a: int(2 * sum(r[a] for r in data)) for a in ARMS}
            tests = {
                a: paired([r["stem"] for r in data], [r["P"] - r[a] for r in data])
                for a in "TR"
            }
            if task == "HSR":
                passed &= all(
                    t["ci95"][0] > 0 and t["sign_p"] < 0.05 for t in tests.values()
                )
            print(task, p, totals, {a: t["sign_p"] for a, t in tests.items()})
            stats[task].append(dict(branch_totals=totals, tests=tests))
    totals = [
        {
            k: sum(v["phases"][p][k] for v in rec.values())
            for k in ("n", "groups", "writes", "copies")
        }
        for p in (0, 1)
    ]
    write(
        root / "report.json",
        dict(
            complete=True,
            passed=bool(passed),
            design=DESIGN,
            at=reader.now(),
            bytes=SIZE,
            stats=stats,
            rows=rows,
            totals=totals,
            cpu=sum(v["cpu"] for v in rec.values()),
            update=sum(v["update"] for v in rec.values()),
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
