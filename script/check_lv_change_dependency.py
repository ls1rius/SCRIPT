"""Offline all-prefix audit, including intervening grid updates with no pair write."""

from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_change_dependency import (
    inputs,
    read,
    write,
    reader,
    transitions,
    Paired,
    FULL,
    ARMS,
    spread,
    change,
)
from script_core.lv_change_pairs import trace_pair


@lru_cache(maxsize=10000)
def grid(n):
    return frozenset(spread(n, FULL))


def reconstruct(events, rule):
    kept = []
    old = {}
    by_time = defaultdict(list)
    trace = {}
    for field, i, x, y, _ in events:
        by_time[i].append((field, x, y))
    known = []
    for i, group in by_time.items():
        left = [max(x) for _, x, _ in group]
        if rule in "MJ":
            scores = [sum(t in x for _, x, _ in group) for t in left]
            old[i] = left[scores.index(max(scores))]
        else:
            old[i] = left[0]
        known.extend((i, f, x, y) for f, x, y in group)
        kept.append(i)
        if len(kept) > 10:
            if rule == "H":
                kept.pop(0)
            else:

                def rank(t):
                    others = set(kept) - {t}
                    slots = grid(i + 1).union(others, {old[z] for z in others})
                    supported = [
                        q
                        for q, _, x, y in known
                        if not x.isdisjoint(slots) and not y.isdisjoint(slots)
                    ]
                    ix = kept.index(t)
                    before = kept[ix - 1] if ix else -1
                    return (
                        -sum(q >= kept[-5] for q in supported) if rule in "PJ" else 0,
                        -len(supported),
                        (t - before) * (kept[ix + 1] - t),
                        t,
                    )

                kept.remove(min(kept[:-5], key=rank))
        trace[i] = tuple((old[t], t) for t in kept)
    return trace


def run(root):
    inputs(root)
    ref = read(root / "report.json")
    assert reader.sha(root / "sealed.json") == ref["sealed"]
    seal = read(root / "sealed.json")
    assert reader.sha(root / "metrics.json") == seal["sha"]
    counters = {a: Counter() for a in ARMS}
    examples = {a: set() for a in ARMS}
    named = {}
    for k, v in read(root / "metrics.json").items():
        banks = {}
        for a in ARMS:
            path = root / "states" / (k + "_" + a)
            assert reader.sha(path) == v["sha"][a]
            banks[a] = Paired.restore(path.read_bytes())
        events = sorted(transitions(banks["E"]), key=lambda e: e[1])
        alltimes = defaultdict(list)
        for f, i, x, y, _ in events:
            alltimes[i].append((f, x, y))
        seq = {a: reconstruct(events, a) for a in "H" + ARMS}
        if not events:
            continue
        final = max(alltimes)
        for a, s in banks.items():
            actual = {
                (s.ordinal(j), s.ordinal(j + 1)) for j in range(FULL, s.used(), 2)
            }
            assert actual == set(seq[a][final])
        if k == "f8DKD78BrQA":
            named = {a: trace_pair(obj, "pose", 6913) for a, obj in banks.items()}
        active = []
        for n in range(min(alltimes), v["n"]):
            if n in alltimes:
                active = (active + [n])[-5:]
                masks = {
                    a: {t for pair in states[n] for t in pair}
                    for a, states in seq.items()
                }
                recent = [(i, f, x, y) for i in active for f, x, y in alltimes[i]]
            if n in alltimes or change(n, FULL) is not None:
                available = {}
                for a in masks:
                    keep = masks[a] | grid(n + 1)
                    available[a] = {
                        (i, f) for i, f, x, y in recent if x & keep and y & keep
                    }
            for a in ARMS:
                lost = available["H"] - available[a]
                examples[a].update((k, i, f) for i, f in lost)
                c = counters[a]
                c["evaluated"] += len(recent)
                c["loss"] += len(lost)
                c["gain"] += len(available[a] - available["H"])
                c["missing"] += len(recent) - len(available[a])
                if n in alltimes:
                    c["committed_loss"] += len(lost)
                    c["committed_gain"] += len(available[a] - available["H"])
                    c["committed_count"] += len(recent)
    for a, c in counters.items():
        for key in ("count", "gain", "loss"):
            assert c["committed_" + key] == seal["checks"][a].get(key, 0)
        c["unique_losses"] = len(examples[a])
    print(counters)
    write(
        root / "prefix.json",
        dict(
            sha=reader.sha(root / "report.json"),
            totals=counters,
            losses={a: sorted(g) for a, g in examples.items()},
            prior=named,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
