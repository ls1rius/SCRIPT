"""Recompute victims via marginal coverage; check stored evidence and prior controls."""

from pathlib import Path
import sys, time
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_asof import (
    inputs,
    read,
    write,
    reader,
    Thumbs,
    ARMS,
    COUNT,
    SIZE,
    DESIGN,
)
from script_core.twin_thumbs import IDX
from script.check_twin_boundary import covers
from script.run_twin_victim import metadata
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def simulate(starts, bounds, a):
    ends = dict(zip(bounds, bounds[1:]))
    keep = []
    for i in range(0, len(starts), 4):
        right = min(i + 4, len(starts))
        new = next((j for j in range(i, right) if starts[j] == j), i)
        keep.append(new)
        if len(keep) <= COUNT:
            continue

        def cost(idx):
            k = keep[idx]
            remain = keep[:idx] + keep[idx + 1 :]
            first = next((j for j in remain if starts[j] == starts[k]), None)
            if a == "AE":
                loss = 2 if first is None else int(first > k)
            else:
                end = min(right, ends[starts[k]])
                loss = max(0, (end if first is None else first) - k)
            blocks = [0] + [j // 4 for j in remain]
            penalty = sum((y - x) ** 2 for x, y in zip(blocks, blocks[1:]))
            return loss, penalty, -k

        keep.pop(min(range(COUNT), key=cost))
    return keep


def main(root):
    _, _, src = inputs(root)
    meta = metadata(src)
    prior = ROOT / read(root / "design.json")["thumbs"]
    ref = read(prior / "report.json")
    rec = read(root / "records.json")
    assert len(rec) == len(ref["rows"]) == 284
    stats = {a: Counter() for a in ("AT", "AV", "AE", "AW")}
    samples = {a: dict(held=[], timed=[]) for a in stats}
    keys = dict(held=[], timed=[])
    rows = []
    for r in ref["rows"]:
        k = r["key"]
        uid, b = k.rsplit("_", 1)
        ev = meta[uid]["evidence_intervals"]
        v = rec[k]
        assert v["n"] == r["n"] and v["groups"] == r["groups"]
        data = {}
        for a in stats:
            if a in ARMS:
                path = root / "states" / f"{k}_{a}.bin"
                assert reader.sha(path) == v["hashes"][a]
                obj = Thumbs.restore(path.read_bytes())
                stats[a]["write_cpu"] += v["updates"][a]
                labels = [obj.core.at(i)[2] for i in range(v["n"])]
                bounds = (
                    [0]
                    + [i for i in range(1, v["n"]) if labels[i] != labels[i - 1]]
                    + [v["n"]]
                )
                assert len(bounds) == r["versions"] + 1
                starts = np.repeat(bounds[:-1], np.diff(bounds)).tolist()
                thumbs = {
                    obj.ordinal(j): bytes(obj.buf(j)[IDX.size :])
                    for j in range(min(v["groups"], COUNT))
                }
                assert sorted(thumbs) == simulate(starts, bounds, a)
                full = {m[0]: img for m, img in obj.core.read()}
                data[a] = dict(sites=sorted(set(thumbs) | set(full)))
                if ev:
                    times = [obj.core.at(i)[0] for i in data[a]["sites"]]
                    data[a]["covered"] = covers(times, ev[b])
                t = time.process_time()
                for left, right in zip(bounds, bounds[1:]):
                    best = None
                    for i in range(left, right):
                        if i in full or (i in thumbs and best not in full):
                            best = i
                        info, pixels = obj.query(i)
                        assert info["evidence"] == best and pixels == full.get(
                            best, thumbs.get(best)
                        )
                        assert info["version"]["start"] == left and info["version"][
                            "invalidated_at"
                        ] == (right if right < v["n"] else None)
                stats[a]["query_check_cpu"] += time.process_time() - t
            else:
                data[a] = r["arms"][a]
        keys["held"].extend([r["stem"]] * r["versions"])
        keys["timed"].extend([r["stem"]] * r["n"])
        for a, d in data.items():
            held = []
            timed = []
            for lo, hi in zip(bounds, bounds[1:]):
                first = next((t for t in d["sites"] if lo <= t < hi), hi)
                held.append(int(first < hi))
                timed.extend([0] * (first - lo) + [1] * (hi - first))
                stats[a]["single" if hi - lo == 1 else "multi"] += held[-1]
            if a not in ARMS:
                assert (sum(held), sum(timed), held[-1]) == (
                    d["held"],
                    d["timed"],
                    d["last"],
                )
            d.update(held=sum(held), timed=sum(timed), last=held[-1])
            stats[a].update({x: d[x] for x in ("held", "timed", "last")})
            if ev:
                stats[a][r["task"]] += d["covered"]
            samples[a]["held"].extend(held)
            samples[a]["timed"].extend(timed)
        rows.append(dict(key=k, arms=data))
    tests = {}
    for metric in ("timed", "held"):
        for a, b in [
            ("AW", "AT"),
            ("AW", "AV"),
            ("AW", "AE"),
            ("AE", "AT"),
            ("AE", "AV"),
        ]:
            delta = np.subtract(samples[a][metric], samples[b][metric])
            t = inference(keys[metric], delta)
            verify(keys[metric], delta, 1, t)
            tests[metric + a + b] = t
    passed = all(
        tests[k]["ci"][0] > 0 and tests[k]["p"] < 0.05
        for k in ["timedAWAT", "timedAWAV", "heldAWAT"]
    )
    cost = {
        k: sum(v[k] for v in rec.values())
        for k in ("n", "groups", "resumes", "cpu", "resized")
    }
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            design=DESIGN,
            bytes=SIZE,
            summary=stats,
            tests=tests,
            cost=cost,
            rows=rows,
        ),
    )
    print(passed, stats)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
