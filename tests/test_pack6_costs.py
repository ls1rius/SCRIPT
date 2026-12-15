import unittest
from collections import Counter

import numpy as np
from PIL import Image

from script.audit_pack6_costs import simulate
from script_core.compact_reader import finish_four
from script_core.key_schedule import arrivals
from script_core.long_memory import encode
from script_core.packed_stream import PackedStream
from script_core.sealed_index import HEADER


class TestCosts(unittest.TestCase):
    def test_count_vs_real(self):
        horizon = 900
        events = list(arrivals(horizon, 192))
        accept = dict(events)
        for stops in [[], [192, 193, 240, 265, 320, 401, 560, 636, 900], [900]]:
            billed = Counter()
            bank = PackedStream()

            def features(images, billed=billed):
                self.assertEqual(len(images), 4)
                billed["mix6"] += len(images)
                return np.tile(np.arange(768, dtype=np.float32), (4, 1))

            for n in range(1, horizon + 1):
                packet = None
                if n in accept:
                    v = encode(Image.new("RGB", (336, 196), "blue"), n * 1000)
                    packet = v[: HEADER.unpack_from(v)[1] + 8]
                count, lost = bank.push(packet, features)
                billed["write"] += count
                billed["evicted"] += lost
                if n in stops:
                    pending = len(bank.pending)
                    paid = finish_four(bank, features)
                    billed["duplicates"] += paid - pending
                    billed["read"] += paid
            billed["pending"] = len(bank.pending)
            actual = simulate(events, horizon, stops)
            self.assertEqual(actual["key8"], len(events))
            self.assertEqual(actual["scan"], len(stops) * 192)
            for k, v in billed.items():
                self.assertEqual(actual[k], v)

    def test_bad_queries(self):
        for stops in [[191], [192, 192], [301]]:
            self.assertRaises(ValueError, simulate, [], 300, stops)
