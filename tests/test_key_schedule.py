import itertools
import unittest

from script_core.key_schedule import arrivals, simulate
from script_core.online_retention import spread


def exact(horizon, capacity, limit, batch):
    """Offline oracle: allow a partial batch even before any need to encode."""
    costs = {frozenset(): 0}
    answer = []
    for n in range(1, horizon + 1):
        current = set(spread(n, capacity))
        step = {}
        for keys, cost in costs.items():
            live = keys & current
            eligible = current - live
            for m in range(len(eligible) + 1):
                if len(eligible) - m > limit:
                    continue
                for group in itertools.combinations(eligible, m):
                    k = live | frozenset(group)
                    step[k] = min(step.get(k, 10**9), cost + (m + batch - 1) // batch)
        costs = step
        answer.append(min(costs.values()))
    return answer


class TestSchedule(unittest.TestCase):
    def test_horizons(self):
        for k in range(2, 8):
            h = 5 * k + 1
            events = list(arrivals(h, k))
            for lim in range(k):
                for b in range(1, lim + 2):
                    got = {
                        n: c // b
                        for n, c, _, _ in simulate(events, k, lim, b, "durable")
                    }
                    best = exact(h, k, lim, b)
                    current = 0
                    for n in range(1, h + 1):
                        current = got.get(n, current)
                        self.assertEqual(current, best[n - 1], (k, lim, b, n))

    def test_oversize(self):
        with self.assertRaises(ValueError):
            list(simulate(arrivals(20, 10), 10, 2, 4, "durable"))
