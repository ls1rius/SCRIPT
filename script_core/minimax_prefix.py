"""Worst-case recovery of the earliest eight sites of spread(n, 16).

All indices are zero-based, and n is the count *after* the current arrival.
The proof counts distinct full-frame slots, not compressed bits or QA scores.
"""

from functools import lru_cache
from itertools import combinations

from script_core.early_memory import demand, spread

# Times at which to count hits, and times at which to charge occupied slots.
CUTS = (((17, 26, 48, 53), (17, 25)), ((24, 34, 49), (21,)), ((17, 24, 34, 35), (17,)))


def target(n):
    if n < 1:
        raise ValueError("empty prefix")
    return tuple(spread(n, 16)[:8])


def certificate(times, cuts):
    """For each index maximize credits less storage charges over possible last hits."""
    if not times or not cuts or min(times) < 8 or min(cuts) < 1:
        raise ValueError("invalid certificate")
    sets = {n: target(n) for n in times}
    prices = {}
    for i in sorted(set().union(*sets.values())):
        hits = sorted(t for t in times if i in sets[t])
        # A hit at t requires continuous retention from i+1 through t.
        excess = max(
            [0] + [j - sum(i < c <= t for c in cuts) for j, t in enumerate(hits, 1)]
        )
        if excess:
            prices[i] = excess
    return prices


def bound(cap):
    return min(
        [8]
        + [(len(c) * cap + sum(certificate(t, c).values())) // len(t) for t, c in CUTS]
    )


def readout(live, n):
    """Keep all exact hits and use nearest ordered substitutes for the rest."""
    goal = target(n)
    if len(live) < len(goal):
        raise ValueError("too few live frames")
    if len(live) == len(goal):
        return tuple(live)
    shared = set(live).intersection(goal)
    return min(
        (z for z in combinations(live, len(goal)) if shared.issubset(z)),
        key=lambda z: (sum(abs(i - j) for i, j in zip(z, goal, strict=True)), z),
    )


@lru_cache(None)
def _cost(n, live):
    t = target(n)
    hits = len(set(live).intersection(t))
    view = readout(live, n)
    return -hits, sum(abs(i - j) for i, j in zip(view, t, strict=True))


def _initial(start):
    # Fill with the earliest frames until a later required site displaces a filler.
    states = []
    for n in range(1, 17):
        required = [x for x in start if x < n]
        fill = [x for x in range(n) if x not in start]
        states.append(tuple(sorted(required + fill[: len(start) - len(required)])))
    return tuple(states)


@lru_cache(None)
def schedule(cap):
    """Synthesize a single repeatable era on the integer grid (16,32].

    Optimize mean overlap then ordered errors only within the enumerated class.
    Global minimax optimality follows from feasible witnesses meeting the cuts.
    """
    if cap not in range(8, 15):
        raise ValueError("expected 8..14 full frames")
    need = bound(cap)
    best = None
    live_sites = {n: set(demand(n)) for n in range(16, 33)}
    for start in combinations(sorted(live_sites[16]), min(cap, len(live_sites[16]))):
        end = tuple(2 * i for i in start)
        if (
            not set(end).intersection(range(16)).issubset(start)
            or _cost(16, start)[0] > -need
        ):
            continue
        states = {start: (0, 0, ())}
        for n in range(17, 33):
            required = set(end).intersection(range(n))
            dest = {}
            for old, (loss, error, path) in states.items():
                available = (set(old) | {n - 1}) & live_sites[n]
                if len(available) < 8 or not required <= available:
                    continue
                for new in combinations(sorted(available), min(cap, len(available))):
                    if not required.issubset(new):
                        continue
                    minus_hits, dist = _cost(n, new)
                    if minus_hits > -need:
                        continue
                    val = loss + minus_hits, error + dist, path + (new,)
                    if new not in dest or val < dest[new]:
                        dest[new] = val
            states = dest
        if end in states:
            score = (*states[end], start)
            if best is None or score < best:
                best = score
    if best is None:
        raise RuntimeError("no feasible cycle")
    return _initial(best[3]) + best[2]


def sites(n, cap):
    if n < 1:
        raise ValueError("empty prefix")
    scale = 1 << ((n - 1) // 32).bit_length()
    u = (n - 1) // scale + 1
    return tuple(scale * j for j in schedule(cap)[u - 1])


def verify(table, cap):
    if len(table) != 32 or table[-1] != tuple(2 * i for i in table[15]):
        raise ValueError("missing doubling seam")
    worst = 8
    old = ()
    for n, ids in enumerate(table, 1):
        if (
            not min(n, 8) <= len(ids) <= cap
            or tuple(sorted(set(ids))) != ids
            or not set(ids) <= set(old) | {n - 1}
        ):
            raise ValueError("invalid transition")
        if n >= 8:
            worst = min(worst, len(set(target(n)).intersection(ids)))
        old = ids
    if worst != bound(cap):
        raise ValueError("does not attain upper bound")
    return worst
