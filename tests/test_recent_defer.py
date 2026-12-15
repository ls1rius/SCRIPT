import itertools
import unittest

import numpy as np
from PIL import Image

from script.audit_recent_defer import MODES, interval_bound, relax, replay, schedule
from script_core.long_memory import encode
from script_core.pooled_key8 import DIM, HEADER, LIMIT
from script_core.recent_defer import DeferredRecent
from script_core.recent_key8 import RecentKey8


class Defer(unittest.TestCase):
    def test_count_bound(self):
        rng = np.random.default_rng(1213)
        for n in range(1, 9):
            for _ in range(60):
                caps = rng.integers(0, 5, n)
                ends = {
                    i: rng.integers(i + 1, n + 1)
                    for i in range(n)
                    if rng.random() < 0.9
                }
                brute = 0
                for k in range(1, len(ends) + 1):
                    if any(
                        all(
                            sum(i <= t < ends[i] for i in subset) <= caps[t]
                            for t in range(n)
                        )
                        for subset in itertools.combinations(ends, k)
                    ):
                        brute = k
                self.assertEqual(interval_bound(ends, caps), brute)

    def test_replay(self):
        def fake(images):
            return np.stack([np.arange(DIM) - im.getpixel((0, 0))[0] for im in images])

        raw = encode(Image.new("RGB", (336, 196), (10, 15, 20)), 0)
        n = 426
        stops = {213, 350, 426}
        sizes = [[11000, 0] for _ in range(n)]
        from script_core.packet_key8 import ROOM
        from script_core.reserved_index import fit

        packets = [HEADER.pack(j * 1000, 10992) + raw[8:11000] for j in range(n)]
        for j, packet in enumerate(packets):
            sizes[j][1] = len(fit(packet, ROOM)) + DIM
        for w in (8, 32):
            drops = schedule(n + 500, w)
            bound = relax(sizes, w, stops, drops)
            snapshots = {}
            for mode in MODES:
                x = RecentKey8(w) if mode == "immediate" else DeferredRecent(w, mode)
                oracle = replay(sizes, w, stops, drops, mode)
                skipped = inputs = peak = 0
                for j, packet in enumerate(packets, 1):
                    if mode == "immediate":
                        committed, _ = x.push(packet, fake)
                        inputs += 4 * bool(committed)
                    else:
                        batches, lost = x.push(packet, fake)
                        inputs += 4 * len(batches)
                        skipped += lost
                        if j in (50, 200, 407):
                            data = x.dump()
                            x = DeferredRecent.restore(data, w, mode)
                            self.assertEqual(x.dump(), data)
                            with self.assertRaises(ValueError):
                                DeferredRecent.restore(data[:-1], w, mode)
                    peak = max(peak, x.size)
                    if j in stops:
                        amount = x.flush(fake)
                        inputs += 4 * ((amount + 3) // 4)
                        self.assertEqual(x.dump(), snapshots.setdefault(j, x.dump()))
                        peak = max(peak, x.size)
                self.assertEqual(peak, oracle["peak"])
                self.assertLessEqual(peak, LIMIT)
                self.assertEqual(inputs, oracle["totals"]["inputs"])
                self.assertEqual(skipped, oracle["totals"].get("skipped", 0))
                self.assertLessEqual(skipped, bound["max_skips"])

    def test_limits_and_promotion(self):
        from script_core.online_retention import spread
        from script_core.recent_defer import promoted

        for w, cap in ((8, 12), (32, 32)):
            for j in range(9000):
                self.assertEqual(promoted(j, w), j in spread(j + 1, 192 - w))
            raw = encode(Image.new("RGB", (336, 196), (30, 100, 20)), 0)
            size = HEADER.unpack_from(raw)[1]

            def fake(images):
                return np.tile(np.arange(DIM), (len(images), 1))

            x = DeferredRecent(w, "longest", cap)
            missed = actual = 0
            stops = {225, 390, 600}
            for j in range(600):
                batches, lost = x.push(
                    HEADER.pack(1000 * j, size) + raw[8 : 8 + size], fake
                )
                actual += 4 * len(batches)
                missed += lost
                self.assertLessEqual(len(x.pending), cap)
                if x.n in stops:
                    x = DeferredRecent.restore(x.dump(), w, "longest", cap)
                    actual += 4 * len(x.finish(fake))
            sim = replay(
                [[8 + size, 8 + size + DIM]] * 600,
                w,
                stops,
                schedule(900, w),
                "longest",
                cap,
            )
            self.assertEqual(
                (actual, missed), (sim["totals"]["inputs"], sim["totals"]["skipped"])
            )
            with self.assertRaises(ValueError):
                DeferredRecent(w, "longest", 0)
