import math
import unittest

import cv2
import numpy as np

from script.report_state_pair import hits, rotate
from script.report_state_pair_query import fractional, score
from script.run_state_pair_query import motion, noun_prompt
from script_core.online_retention import spread
from script_core.state_pair import (
    COUNT,
    FRAME,
    HEIGHT,
    SLOT,
    WIDTH,
    features,
    overlaps,
    thumb,
)
from script_core.state_pair_bank import HEAD, SIZE, PairBank, validate


def packet(t, data=b"x"):
    return FRAME.pack(1000 * t, len(data)) + data


class TestPair(unittest.TestCase):
    def test_all_prefixes(self):
        def quality(t):
            return (t * 11) % 7

        def rank(seq):
            times = list(map(validate, seq))
            self.assertEqual(times, list(range(n - 3, n + 1)))
            return quality(times[0])

        b = PairBank()
        for n in range(1563):
            b.push(packet(n), rank)
            if n % 29 == 0:
                b = PairBank.restore(bytes(b.storage))
            self.assertLessEqual(len(b.storage), 2**20)
            self.assertEqual(len(b.storage), SIZE)
            starts = [validate(u) for u, _ in b.read()]
            eligible = list(range(3, n + 1, 18))
            expected = [
                max(range(18 * i, min(n - 2, 18 * i + 15)), key=quality)
                for i in spread(len(eligible), COUNT)
            ]
            self.assertEqual(starts, expected)

    def test_invalid(self):
        b = PairBank()
        for i in range(3):
            b.push(packet(i), None)
        before = bytes(b.storage)
        for bad in (
            packet(4),
            packet(3, b""),
            packet(3, b"a" * SLOT),
            packet(3)[:-1],
            FRAME.pack(3001, 1) + b"a",
            packet(3),
        ):
            with self.assertRaises(ValueError):
                b.push(bad, lambda _: math.nan)
            self.assertEqual(before, bytes(b.storage))
        b.push(packet(3), lambda _: 0)
        with self.assertRaises(ValueError):
            PairBank.restore(b.storage[:-1])
        for off in (HEAD.size, HEAD.size + 2 * COUNT * SLOT):
            bad = bytearray(b.storage)
            FRAME.pack_into(bad, off, 7000, 1)
            with self.assertRaises(ValueError):
                PairBank.restore(bad)
        HEAD.pack_into(b.storage, 0, 4, -math.inf)
        with self.assertRaises(ValueError):
            PairBank.restore(b.storage)

    def test_causal(self):
        data = np.random.default_rng(19).integers(
            256, size=(18, 56, 96, 3), dtype=np.uint8
        )
        x, m = features(data)
        self.assertEqual(x.shape, (15, 123))
        for i in range(15):
            v, mag = features(data[i : i + 4])
            np.testing.assert_array_equal(x[i], v[0])
            self.assertEqual(m[i], mag[0])
        with self.assertRaises(ValueError):
            features(data[:3])

    def test_motion(self):
        packets = [
            packet(
                i,
                cv2.imencode(".jpg", np.full((HEIGHT, WIDTH, 3), i * 15, np.uint8))[
                    1
                ].tobytes(),
            )
            for i in range(4)
        ]
        self.assertEqual(motion(packets), features(list(map(thumb, packets)))[1][0])
        self.assertEqual(motion(packets), 45)
        with self.assertRaises(ValueError):
            thumb(packet(1))

    def test_boundary(self):
        starts = np.arange(30)[:, None] * 18 + np.arange(15)
        m = overlaps([0, 1, 30, 31, 170, 171, 180, 181, 5390, 5391], starts)
        self.assertEqual(m.sum((0, 1)).tolist(), [0, 1, 3, 3, 1, 0, 0, 1, 1, 0])
        self.assertEqual(
            hits(m[:, :, 2], {"first": np.zeros(30, int)}), {"first": 15, "phase": 3}
        )
        self.assertFalse(m[0, 0, 3])

    def test_source(self):
        d = {i: {"video": i // 2} for i in range(6)}
        v = rotate(d, d)
        self.assertEqual(set(v.values()), set(d))
        self.assertTrue(all(d[k] != d[t] for k, t in v.items()))
        with self.assertRaises(ValueError):
            rotate([0, 1, 2], d)

    def test_queries(self):
        self.assertEqual(noun_prompt("tea_cup_(object)"), "a photo of a tea cup")
        s = np.zeros((2, 60))
        s[1, -1] = 1
        z = score(np.arange(30) * 18, s, [(1, False), (29 * 180 + 30, True)], 0, [1])
        self.assertEqual(
            [z[k] for k in ["event", "uid_event", "present", "1", "other", "first"]],
            [1, 0, 2, 1, 1, 1],
        )
        self.assertAlmostEqual(z["random"], 1 - 22 * 21 / (30 * 29))
        z = score(np.arange(30) * 18, s, [(29 * 180 + 30, True)], 0, [1])
        self.assertEqual([z[k] for k in ["8", "30", "distinct", "uid"]], [0, 1, 1, 0])
        s[0, 0] = math.nan
        with self.assertRaises(ValueError):
            score(np.arange(30) * 18, s, [(1, True)], 0, [])
        self.assertEqual(fractional(["a", "b"], [0.0, 0.0])["p"], 1)


class TestFlex(unittest.TestCase):
    def test_live_reference(self):
        from script_core.state_pair_flex import Flex

        b = Flex()
        live = {}
        for t in range(641):

            def value(j):
                return (j * 17) % 11

            b.push(packet(t), lambda p: value(validate(p[0])))
            if t % 18 >= 3:
                j = t - 3
                # Independently specify the feasible insertion set and remove
                # the worse interval when the new one collides.
                rival = [u for u in live if j - u <= 3]
                live[j] = value(j)
                if rival:
                    drop = min(rival + [j], key=lambda u: (live[u], -u))
                    del live[drop]
                if len(live) > 30:
                    del live[min(live, key=lambda u: (live[u], -u))]
            if t % 13 == 0:
                b = Flex.restore(b.storage)
            self.assertEqual(sorted(live), [validate(a) for a, c in b.read()])
            self.assertLessEqual(len(b.storage), 2**20)

    def test_flex_snapshot(self):
        from script_core.state_pair_flex import Flex

        b = Flex()
        for i in range(3):
            b.push(packet(i), None)
        before = bytes(b.storage)
        with self.assertRaises(ValueError):
            b.push(packet(3), lambda _: float("inf"))
        self.assertEqual(before, b.storage)
        with self.assertRaises(ValueError):
            Flex.restore(before[:-1])
        with self.assertRaises(ValueError):
            b.push(packet(4), None)
