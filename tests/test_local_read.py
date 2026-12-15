import unittest

from script_core.local_read import select


class TestRead(unittest.TestCase):
    def test_chronological_quota(self):
        t = list(range(192))
        arms = select(t, [0.0] * 192)
        self.assertEqual(arms["global"], list(range(16)))
        self.assertEqual(arms["last"], list(range(176, 192)))
        self.assertEqual(arms["local"], list(range(160, 176)))
        self.assertEqual(arms["floor8"], list(range(8)) + list(range(160, 168)))
        self.assertEqual(arms["uniform"][::15], [160, 191])
        for times in arms.values():
            self.assertEqual(times, sorted(set(times)))
            self.assertEqual(len(times), 16)

    def test_already_recent(self):
        t = [i + 0.5 for i in range(192)]
        arms = select(t, t)
        self.assertEqual(arms["floor8"], arms["global"])
        self.assertEqual(arms["last"], arms["local"])
        sparse = t[:180] + [v + 1 for v in t[180:]]
        with self.assertRaises(ValueError):
            select(sparse, t)
        with self.assertRaises(ValueError):
            select(t, t[:-1] + [float("nan")])
