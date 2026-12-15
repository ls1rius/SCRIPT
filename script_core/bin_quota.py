"""Read 16 images from a chronological 192-slot memory with a dense 32-slot tail."""

import math


def strata(q):
    if type(q) is not int or not 0 <= q <= 16:
        raise ValueError("expected integer number of strata in [0,16]")
    return [range(160 + 32 * i // q, 160 + 32 * (i + 1) // q) for i in range(q)]


def ranking(scores):
    if len(scores) != 192 or not all(math.isfinite(x) for x in scores):
        raise ValueError("expected 192 finite query scores")
    return sorted(range(192), key=lambda i: (-float(scores[i]), i))


def representatives(scores, groups, center=False):
    if center:
        return [(b.start + b.stop - 1) // 2 for b in groups]
    return [max(b, key=scores.__getitem__) for b in groups]


def fill(order, seeds):
    selected = set(seeds)
    for i in order:
        if len(selected) == 16:
            break
        selected.add(i)
    return sorted(selected)


def adaptive(scores, q=4, center=False):
    """Meet q disjoint lower bounds, then spend all spare slots by score."""
    return fill(ranking(scores), representatives(scores, strata(q), center))


def sweep(scores):
    order = ranking(scores)
    recent = [i for i in order if i >= 160]
    history = [i for i in order if i < 160]
    curves = {k: [] for k in ("top", "stratified", "center", "endpoints", "adaptive")}
    for q in range(17):
        groups = strata(q)
        best = representatives(scores, groups)
        mid = representatives(scores, groups, True)
        ends = mid if q < 2 else [160 + round(i * 31 / (q - 1)) for i in range(q)]
        for k, ids in [
            ("top", recent[:q]),
            ("stratified", best),
            ("center", mid),
            ("endpoints", ends),
        ]:
            curves[k].append(sorted(history[: 16 - q] + ids))
        curves["adaptive"].append(fill(order, best))
    return curves


def random_hit(q, inside, history_hit):
    """Exact expectation with independent uniform draws from each tail bin."""
    if history_hit:
        return 1.0
    return 1.0 - math.prod(1 - sum(i in inside for i in g) / len(g) for g in strata(q))
