"""Shift one unprotected recent image, reusing unchanged inputs."""

from script_core.mixed_read import mixed


def variants(times, scores):
    original = mixed(times, scores)
    protected = sorted(range(192), key=lambda j: (-scores[j], j))[:8]
    variants = {}
    for tag, j in [("first", 161), ("second", 165)]:
        if (
            j in protected
            or j + 1 in protected
            or times[j + 1] in original
            or times[j] not in original
        ):
            continue
        ts = original.copy()
        ts[original.index(times[j])] = times[j + 1]
        assert ts == sorted(set(ts)) and len(set(ts) & set(original)) == 15
        assert all(times[t] in ts for t in protected)
        variants[tag] = ts
    return original, variants
