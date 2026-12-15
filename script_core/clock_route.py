"""Route explicit question times to the cache, otherwise use visual similarity."""

from script_core.capacity_curve import top16
from script_core.clock_query import nearest, target


def retrieve(stem, times, get_scores):
    """get_scores is lazy, over only the resident images."""
    if times != sorted(set(times)) or len(times) < 16:
        raise ValueError("invalid grid")
    if len(times) == 16:
        return times.copy()
    center = target(stem)
    if center is not None:
        return nearest(times, center)
    return top16(times, get_scores(), range(len(times)))
