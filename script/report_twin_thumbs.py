"""Independent block and eviction simulation, all as-of queries, and interval coverage."""

import sys, time
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_thumbs import (
    inputs,
    reader,
    read,
    write,
    Thumbs,
    ARMS,
    COUNT,
    SIZE,
    DESIGN,
    IDX,
)
from script.run_twin_victim import metadata
from script.report_twin_ledger import normalized
from script.report_mid_ties import inference
from script.check_twin_boundary import covers


def simulate(start, delta, arm):
    chosen = []
    for i in range(0, len(start), 4):
        g = i // 4
        positions = range(i, min(i + 4, len(start)))
        if arm[0] == "N":
            winner = i + int(np.argmax(delta[i : i + 4]))
        elif arm[0] == "A":
            winner = next((k for k in positions if start[k] == k), i)
        else:
            winner = i
        if len(chosen) == COUNT:
            ids = chosen + [winner]
            freq = Counter(start[k] for k in ids)
            block = [0] + [k // 4 for k in ids]
            gaps = np.diff(block)
            penalty = gaps[:-1] * gaps[1:]
            eligible = [
                j for j, k in enumerate(chosen) if arm[1] == "T" or freq[start[k]] > 1
            ]
            if not eligible:
                eligible = list(range(COUNT))
            victim = min(eligible, key=lambda j: (penalty[j], -j))
            chosen.pop(victim)
        chosen.append(winner)
    return chosen


def audit(root, k, v):
    results = {}
    for a in ARMS:
        f = root / "states" / f"{k}_{a}.bin"
        assert reader.sha(f) == v["hashes"][a]
        s = Thumbs.restore(f.read_bytes())
        n = v["n"]
        base = s.core
        ts, jumps, labels, lengths = map(list, zip(*(base.at(i) for i in range(n))))
        bounds = [0] + [i for i in range(1, n) if labels[i] != labels[i - 1]] + [n]
        starts = np.repeat(bounds[:-1], np.diff(bounds)).tolist()
        assert all(lengths[i] == i - starts[i] + 1 for i in range(n))
        small = {s.ordinal(j): j for j in range(min(COUNT, s.header[1]))}
        assert sorted(small) == simulate(starts, jumps, a)
        full = {m[0]: p for m, p in base.read()}
        sites = set(full) | set(small)
        cpu = 0.0
        held = timed = end_hit = 0
        for lo, hi in zip(bounds, bounds[1:]):
            best = None
            for i in range(lo, hi):
                if i in full or (i in small and best not in full):
                    best = i
                t = time.process_time()
                info, data = s.query(i)
                cpu += time.process_time() - t
                expected = (
                    full[best]
                    if best in full
                    else (
                        bytes(s.buf(small[best])[IDX.size :]) if best in small else None
                    )
                )
                assert info["evidence"] == best and data == expected
                assert info["version"]["start"] == lo and info["version"][
                    "invalidated_at"
                ] == (hi if hi < n else None)
                timed += int(best is not None)
            held += int(best is not None)
            end_hit = int(best is not None)
        assert s.query() == s.query(n - 1)
        results[a] = dict(
            held=held, timed=timed, last=end_hit, sites=sorted(sites), cpu=cpu
        )
    return dict(
        key=k, versions=len(bounds) - 1, n=n, groups=v["groups"], arms=results, ts=ts
    )


def main(root):
    small, edge, src = inputs(root)
    records = read(root / "records.json")
    assert len(records) == 284
    checks = [audit(root, k, v) for k, v in records.items()]
    meta = metadata(src)
    for r in checks:
        uid, b = r["key"].rsplit("_", 1)
        q = meta[uid]
        r.update(task=q["task"], stem=normalized(q))
        ev = q["evidence_intervals"]
        ts = r.pop("ts")
        for v in r["arms"].values():
            v["covered"] = covers([ts[j] for j in v["sites"]], ev[b]) if ev else None
    total = {k: sum(r[k] for r in checks) for k in ["versions", "n", "groups"]}
    total.update(
        {k: sum(v[k] for v in records.values()) for k in ["cpu", "resized", "resumes"]}
    )
    summary = {}
    for a in ARMS:
        d = {
            k: sum(r["arms"][a][k] for r in checks)
            for k in ["held", "timed", "last", "cpu"]
        }
        d["write_cpu"] = sum(v["updates"][a] for v in records.values())
        for task in ["HSR", "EOR"]:
            data = [
                r["arms"][a]["covered"]
                for r in checks
                if r["task"] == task and r["arms"][a]["covered"] is not None
            ]
            assert len(data) == (136 if task == "HSR" else 110)
            d[task] = sum(data)
        summary[a] = d
    keys = np.repeat([r["stem"] for r in checks], [r["versions"] for r in checks])
    tests = {}
    for a, b in [("AV", "AT"), ("AV", "FV"), ("AV", "NV"), ("NV", "NT"), ("FV", "FT")]:
        # Inference aggregates counts within stem. Expand matched denominators with zeros.
        delta = np.concatenate(
            [
                np.r_[
                    r["arms"][a]["held"] - r["arms"][b]["held"],
                    np.zeros(r["versions"] - 1, int),
                ]
                for r in checks
            ]
        )
        tests[a + b] = inference(keys, delta)
    passed = all(
        tests[k]["ci"][0] > 0 and tests[k]["p"] < 0.05 for k in ["AVAT", "AVFV"]
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            design=DESIGN,
            bytes=SIZE,
            totals=total,
            summary=summary,
            tests=tests,
            rows=checks,
        ),
    )
    print(passed, total, summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
