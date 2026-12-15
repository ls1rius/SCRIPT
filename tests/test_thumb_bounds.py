import unittest, itertools
from script.check_twin_thumbs import match


class TestThumbBound(unittest.TestCase):
    def test_short_streams(self):
        for transitions in itertools.product((0, 1), repeat=8):
            seq = list(itertools.accumulate((0,) + transitions))
            blocks = [set(seq[i : i + 4]) for i in range(0, len(seq), 4)]
            for full in [set(), {seq[0]}, {seq[3], seq[8]}]:
                oracle = max(
                    len(set(picks) | full) for picks in itertools.product(*blocks)
                )
                self.assertEqual(match(blocks, full), oracle)
