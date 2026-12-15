import unittest

from script.audit_key_envelope import certificate, lower_bound
from script_core.key_envelope import intervals, terminal_start
from script_core.online_retention import spread


def replay(k, b, limit, start, end):
    original = set(spread(start, k))
    ready = original.copy()
    writes = 0
    for n in range(start + 1, end + 1):
        current = set(spread(n, k))
        ready.intersection_update(current)
        missing = current - ready
        if len(missing) > limit:
            ready.update(sorted(missing, key=lambda i: f"{i:032b}"[::-1])[:b])
            writes += b
    unkeyed = len(current - ready)
    demand = len(current - original)
    return (
        writes,
        ((unkeyed + b - 1) // b) * b,
        ((demand + b - 1) // b) * b,
        writes + unkeyed - demand,
    )


class EnvelopeTest(unittest.TestCase):
    def test_compression(self):
        for k, b, m, d in [(5, 2, 2, 11), (8, 3, 4, 17), (9, 3, 3, 16), (6, 2, 5, 4)]:
            stop = terminal_start(k, m, d)
            cases = {(w, q, c, lost) for _, _, w, q, c, lost in intervals(k, b, m, d)}
            all_pairs = {
                replay(k, b, m, s, u)
                for s in range(k, stop + 10)
                for u in range(s + 1, s + d + 1)
            }
            self.assertEqual(cases, {r for r in all_pairs if r[0]})

    def test_certificate(self):
        for k, b, d in [(6, 2, 11), (10, 3, 20), (12, 2, 32)]:
            m = certificate(k, b, d)["zero_loss_allowance"]
            self.assertTrue(any(x[-1] for x in intervals(k, b, m - 1, d)))
            self.assertFalse(any(x[-1] for x in intervals(k, b, m, d)))

    def test_explicit_failure(self):
        self.assertEqual(lower_bound(217, 292, 439)["min_query"], 48)
        self.assertEqual(replay(192, 16, 32, 217, 439), (80, 32, 96, 1))
        self.assertEqual(replay(192, 16, 48, 217, 439)[-1], 0)
