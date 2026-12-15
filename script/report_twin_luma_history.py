"""Independent causal eviction replay and cross-proxy historical queries."""

from collections import Counter
from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_history import (
    inputs,
    read,
    reader,
    write,
    History,
    ARMS,
    DESIGN,
    COUNT,
    IDX,
)
from script_core.twin_small import Small
from script.report_twin_ledger import normalized
from script.run_twin_edge import metadata
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def simulate(log, a, capacity):
    # Compute all counterfactual removals from the current prefix, ignoring main slots.
    n = len(log)
    starts = [j for j, v in enumerate(log) if v[3] == 1]
    ends = dict(zip(starts, starts[1:] + [n]))
    retained = []
    indices = np.arange(capacity + 1)
    for lo in range(0, n, 4):
        hi = min(lo + 4, n)
        ids = range(lo, hi)
        if a[0] == "N":
            pick = max(ids, key=lambda i: log[i][1])
        elif a[0] == "B":
            pick = next((i for i in ids if log[i][3] == 1), lo)
        else:
            pick = lo
        retained.append(pick)
        if len(retained) <= capacity:
            continue
        tick = np.array(retained)
        blocks = tick // 4
        gap = np.diff(np.r_[0, blocks])
        loss = np.zeros(capacity, int)
        if a[1] == "W":
            # Only the first representative of a run contributes coverage.
            first = set()
            for j, i in enumerate(retained[:-1]):
                s = i + 1 - log[i][3]
                if s not in first:
                    first.add(s)
                    loss[j] = min(ends[s], hi, retained[j + 1]) - i
        penalty = (
            gap.dot(gap) - gap[:-1] ** 2 - gap[1:] ** 2 + (gap[1:] + gap[:-1]) ** 2
        )
        victim = np.lexsort((-indices[:-1], penalty, loss))[0]
        retained.pop(victim)
    return retained


def evaluate(sites, starts, action, windows, times):
    live = set(sites)
    score = Counter()
    indices = []
    prev = None
    for i, start in enumerate(starts):
        if i == start:
            prev = None
        if i in live:
            prev = i
        indices.append(prev)
        if prev is None:
            score["missing"] += 1
            continue
        score["available"] += 1
        score["age"] += i - prev
        score["aligned" if action[prev] == action[i] else "cross"] += 1
        score["direct"] += int(i == prev)
    for i in range(len(starts)):
        if i == len(starts) - 1 or starts[i + 1] != starts[i]:
            score["runs"] += 1
            score["held"] += int(indices[i] != None)
            if starts[i] == i:
                score["singleton"] += 1
                score["single_held"] += int(i in live)
    if windows:
        score["covered"] = int(
            all(any(lo <= times[i] <= hi for i in live) for lo, hi in windows)
        )
    score["last"] = int(indices[-1] != None)
    score["n"] = len(starts)
    return score, indices


def main(root):
    small, _, src = inputs(root)
    cfg = read(root / "design.json")
    action = ROOT / cfg["action"]
    assert reader.sha(action / "records.json") == cfg["action_sha"]
    prior = read(action / "records.json")
    meta = metadata(src)
    sealed = read(root / "sealed.json")
    assert (
        reader.sha(root / "records.json") == sealed["records"]
        and sealed["design"] == DESIGN
    )
    rows = []
    cpu = Counter()
    for k, v in read(root / "records.json").items():
        uid, b = k.rsplit("_", 1)
        q = meta[uid]
        ev = q["evidence_intervals"]
        windows = ev[b] if ev else None
        path = action / "states" / (k + "_P.bin")
        assert reader.sha(path) == prior[k]["arms"]["P"]["sha"]
        ref = Small.restore(path.read_bytes())
        n = v["n"]
        assert ref.header[5] == n
        acts = [ref.at(i) for i in range(n)]
        versions = [i + 1 - z[3] for i, z in enumerate(acts)]
        r = dict(key=k, task=q["task"], stem=normalized(q), n=n, arms={})
        for a in ARMS:
            path = root / "states" / (k + "_" + a)
            assert reader.sha(path) == v["arms"][a]["sha"]
            s = History.restore(path.read_bytes())
            assert s.header == (a, (n + 3) // 4)
            log = [s.core.at(i) for i in range(n)]
            times = [v1[0] for v1 in log]
            assert times == [z[0] for z in acts]
            starts = [i + 1 - z[3] for i, z in enumerate(log)]
            full = {r0[0]: z for r0, z in s.core.read()}
            thumb = {i: bytes(s.buf(j)[IDX.size :]) for j, i in enumerate(s.sites())}
            for cap in [32, COUNT]:
                picks = simulate(log, a, cap)
                score, ids = evaluate(
                    set(picks) | set(full), starts, versions, windows, times
                )
                r["arms"][a + str(cap)] = dict(score)
                if cap == 32:
                    continue
                assert picks == sorted(thumb)
                tick = time.process_time()
                for i, x in enumerate(ids):
                    version, j, buf = s.query(i)
                    assert (
                        version["ordinal"] == i
                        and version["inferred_start"] == starts[i]
                    )
                    assert j == x and buf == full.get(j, thumb.get(j))
                cpu[a] += time.process_time() - tick
            r["arms"]["main"] = dict(
                evaluate(set(full), starts, versions, windows, times)[0]
            )
        rows.append(r)
    assert len(rows) == 284
    stats = {}
    for label, part in [("all", rows), ("over69", [r for r in rows if r["n"] > 276])]:
        totals = {}
        for a in rows[0]["arms"]:
            sums = Counter()
            for r in part:
                sums.update(r["arms"][a])
                sums[r["task"]] += r["arms"][a].get("covered", 0)
            totals[a] = dict(sums)
        tests = {}
        for cap in (32, 69):
            for control in ("FT", "BT"):
                z = []
                keys = []
                for r in part:
                    i, j = [
                        r["arms"][a + str(cap)].get("aligned", 0)
                        for a in ("BW", control)
                    ]
                    keys.extend([r["stem"]] * r["n"])
                    z.extend([i - j] + [0] * (r["n"] - 1))
                t = inference(keys, np.array(z))
                verify(keys, z, 1, t)
                tests[control + str(cap)] = t
        stats[label] = dict(branches=len(part), totals=totals, tests=tests)
    passed = all(
        stats["all"]["tests"][k]["ci"][0] > 0 and stats["all"]["tests"][k]["p"] < 0.05
        for k in ["FT69", "BT69"]
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            passed=passed,
            design=DESIGN,
            sealed=reader.sha(root / "sealed.json"),
            stats=stats,
            query_cpu=cpu,
            rows=rows,
        ),
    )
    print(passed, stats["all"]["totals"]["BW69"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
