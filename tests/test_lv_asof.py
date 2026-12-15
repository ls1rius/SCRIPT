import unittest, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from test_lv_journal import book
from script_core.lv_asof import AsOf, ARMS, HEADER, ROOM, CAP, SIZE, choose_victim


class AsOfTest(unittest.TestCase):
    def test_victim(self):
        rng = np.random.default_rng(33)
        for _ in range(35):
            ids = rng.permutation(np.arange(0, 64, 4) + rng.integers(0, 4, 16))
            ends = np.r_[0, np.flatnonzero(rng.random(67) < 0.15) + 1, 68]
            order = sorted([*ids, 66])

            def loss(i):
                keep = [k for k in order if k != i]
                gaps = np.diff([0] + [k // 4 for k in keep])
                lo, hi = next((x, y) for x, y in zip(ends, ends[1:]) if x <= i < y)
                return (
                    sum(not any(lo <= k <= t for k in keep) for t in range(i, hi)),
                    sum(gaps * gaps),
                    -i,
                )

            self.assertEqual(
                ids[choose_victim(ids, 66, "W", ends, 0)], min(ids, key=loss)
            )

    def test_resume(self):
        for arm in ARMS:
            s = AsOf("clip", book(), arm)
            m = s.matrix()
            n = CAP + 25 if arm == "AW" else 1591
            raw = []
            for i in range(n):
                key = np.zeros(768, np.int8)
                v = (i // 7) % 6
                raw.append(v)
                key[39 + v] = 127
                s.push(HEADER.pack(i, 1).ljust(ROOM, b"x"), key, m)
                if i in (0, 1, 3, 1518, 1523, 1577, CAP + 3):
                    s = AsOf.restore(s.encode())
            s.close()
            s = AsOf.restore(s.encode())
            self.assertLessEqual(SIZE, 2**20)
            first = max(0, n - CAP)
            self.assertEqual(
                s.runs().tolist(),
                [first] + [i for i in range(first + 1, n) if i % 7 == 0] + [n],
            )
            for i in range(first, n, 41):
                rec = s.evidence_at(i)
                hits = [k for k in s.sites() if max(first, i - i % 7) <= k <= i]
                self.assertEqual(
                    None if rec is None else rec[0], max(hits, default=None)
                )
            if first:
                with self.assertRaises(LookupError):
                    s.evidence_at(first - 1)
