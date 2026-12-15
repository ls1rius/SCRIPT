import io
import itertools
import struct
import unittest

import cv2
import numpy as np

from script.check_frame_coupling import verify
from script.report_lv_coupling import per_question
from script.report_lv_endpoints import count_hits
from script.report_twin_coupling import outcomes
from script.run_key8_full import diff, replay
from script_core.endpoint_pairs import ARMS, SIZE, Endpoints, stamp
from script_core.frame_coupling import coupling, paths, thumbnails
from script_core.online_retention import spread
from script_core.sealed_index import HEADER


def packet(t):
    return HEADER.pack(t * 1000, 4) + b"test"


class TestFrameCoupling(unittest.TestCase):
    def test_all_paths(self):
        frames = np.random.default_rng(2).integers(
            256, size=(16, 196, 336, 3), dtype=np.uint8
        )
        z = thumbnails(frames)
        np.testing.assert_array_equal(z[:, 0], frames[:, :14, :14, 0].sum((1, 2)))
        tables = [
            list(range(16)),
            [0, 1, 2, 3, 5, 7, 9, 11, 13, 15, 18, 21, 24, 27, 30, 33],
        ]
        for t in tables:
            p = coupling(frames, t)
            audit = verify(frames, t, t, p)
            if t == tables[0]:
                costs = []
                for v in itertools.combinations(range(7), 3):
                    costs.append(
                        sum(
                            int((np.diff(z[i], axis=0) ** 2).sum()) for i in paths(8, v)
                        )
                    )
                self.assertEqual([audit["C"], audit["D"]], [min(costs), max(costs)])
            f = np.random.default_rng(8).integers(-999, 999, (8, 16))

            def additive(name, f=f, p=p):
                return sum(f[j, k] for bit in "01" for j, k in enumerate(p[name + bit]))

            self.assertEqual(additive("C"), additive("D"))

    def test_ties_and_failures(self):
        x = np.zeros((8, 196, 336, 3), np.uint8)
        p = coupling(x, range(8))
        self.assertEqual(p["C0"], p["D0"])
        self.assertEqual(p["C0"], [0, 3, 5, 7])
        with self.assertRaises(ValueError):
            coupling(x[:7], range(7))
        with self.assertRaises(ValueError):
            coupling(x, [1] * 8)
        with self.assertRaises(AssertionError):
            verify(x, range(8), range(8), dict(p, D1=p["D0"]))

    def test_no_ensemble(self):
        x = outcomes([[2, 1], [1, 2]], [[1, 2], [2, 1]], 0, 1)
        self.assertEqual(x["common"], 0.25)
        self.assertEqual(x["branch"], 0.5)
        x = outcomes([[0, 0]] * 2, [[0, 0]] * 2, 0, 1)
        self.assertEqual(x["common"], 0)
        z = {
            "original": [1.0, 1.0, 0.0, 0.0],
            "projected": [1.0, 1.01, 0.0, 0.0],
            "presentation": list(range(16)),
            "image_tokens": 1344,
        }
        votes, _, hits = per_question(z, 1, (2, 4))
        self.assertEqual((votes.sum(), hits), (13, 2))

    def test_intervals(self):
        times = list(range(24))
        for i in range(24):
            for j in range(i + 1, 25):
                x = count_hits(times, i, j)
                self.assertEqual(x["trade"], int(j - i == 2 and i % 2 == 0))
                self.assertEqual(x["Pcap"], x["Scap"])
        self.assertEqual(count_hits(times, 25, 27)["n"], 0)

    def test_endpoint_prefixes(self):
        def score(seq):
            t = [stamp(p) // 1000 for p in seq]
            self.assertEqual(t, list(range(t[0], t[0] + 4)))
            return t[0] * 3 % 5

        banks = {m: Endpoints(m) for m in ARMS}
        for n in range(1, 2241):
            for m, b in banks.items():
                b.push(packet(n - 1), score)
                if n % 89 == 0 or n <= 20:
                    banks[m] = Endpoints.restore(b.data)
            if n % 9 == 0 or n in (1727, 1728, 1729, 2240):
                picks = []
                for block in spread(n // 18, 96):
                    for h in (0, 9):
                        j = block * 18 + h
                        first = max(range(j, j + 6), key=lambda k: k * 3 % 5)
                        picks.extend([first, first + 3])
                for m, b in banks.items():
                    self.assertLessEqual(len(b.data), 2**20)
                    ids = [
                        i
                        for j, i in enumerate(picks)
                        if (j // 2 if m[0] == "P" else j) % 2 == int(m[1])
                    ]
                    self.assertEqual([stamp(p) // 1000 for p in b.entries()], ids)

    def test_corruption(self):
        b = Endpoints("P0")
        for i in range(3):
            b.push(packet(i), None)
        with self.assertRaises(ValueError):
            b.push(packet(2), None)
        with self.assertRaises(ValueError):
            b.push(packet(3), lambda p: float("nan"))
        self.assertEqual(len(b.data), SIZE)
        with self.assertRaises(ValueError):
            Endpoints.restore(b.data[:-1])

    def test_full_ingest(self):
        jpeg = cv2.imencode(".jpg", np.zeros((196, 336, 3), np.uint8))[1].tobytes()
        data = b"".join(
            struct.pack("<I", 8 + len(jpeg)) + HEADER.pack(t * 1000, len(jpeg)) + jpeg
            for t in range(421)
        )
        state, n, stops = replay(
            io.BytesIO(data), lambda _: np.ones(768), lambda _: None
        )
        self.assertEqual(stops, 5)
        self.assertLess(n, 421)
        self.assertTrue(diff(state.storage, state.storage)["match"])
        changed = bytearray(state.storage)
        changed[-1] -= 1
        self.assertEqual(diff(state.storage, changed)["keys_changed"], 1)
        with self.assertRaises(ValueError):
            replay(io.BytesIO(bytes(4)), None, None)


class TestTwoFrames(unittest.TestCase):
    def test_position_balanced(self):
        from script.report_lv_two import audit
        from script.run_lv_two import views

        t = list(range(192))
        for j in range(1, 190):
            r = views(t, j)
            self.assertEqual(audit(r, t[j - 1 : j + 3], (j, j + 2)), r["AB"].index(j))
        for j in (0, 190):
            with self.assertRaises(ValueError):
                views(t, j)

    def test_interaction(self):
        from script.report_lv_two import effects

        x = {
            "AB": np.array([5, 4]),
            "LR": np.array([0, 0]),
            "AR": np.array([2, 1]),
            "LB": np.array([3, 2]),
        }
        result = effects(x)
        np.testing.assert_array_equal(result["paired_minus_split"], [0, 1])
        np.testing.assert_array_equal(
            result["two_minus_one"] - result["one_minus_none"],
            2 * result["paired_minus_split"],
        )
