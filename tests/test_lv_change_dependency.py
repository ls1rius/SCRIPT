import unittest, io, json
from PIL import Image
import numpy as np
from script_core.lv_mixed import BOOK, SIZE, HEADER
from script_core.lv_change_pairs import FULL, trace_pair
from script_core.lv_change_dependency import Dependency as Paired, ARMS


class PairTest(unittest.TestCase):
    def test_conflict_and_restart(self):
        buf = io.BytesIO()
        Image.new("RGB", (336, 196), "orange").save(buf, "JPEG")
        payload = buf.getvalue()
        book = (
            json.dumps(dict(fields={k: ["null", "a", "b", "c"] for k in "abcde"}))
            .encode()
            .ljust(BOOK, b"\0")
        )
        mat = np.zeros((64, 768), np.float32)
        for j in range(3):
            mat[26 + j, j] = 1
        # Only object changes. A singleton intervenes before each pair.
        values = [1, 1] + [v for i in range(60) for v in [3, 2 - i % 2, 2 - i % 2]]
        for a in ARMS:
            s = Paired("x", book, a)
            for i, v in enumerate(values):
                key = np.ones(768, np.int8)
                key[v - 1] = 20
                s.push(HEADER.pack(i, len(payload)) + payload, key, mat)
                if i == 4:
                    self.assertEqual(s.used(), FULL + 2)
                    self.assertEqual(s.ordinal(FULL + 1), 4)
                    self.assertEqual(
                        list(s.active_slots()), [0, 1, 2, 3, 4, FULL, FULL + 1]
                    )
                    s = Paired.restore(s.encode())
                if i % 11 == 1:
                    s = Paired.restore(s.encode())
            self.assertEqual(s.info[2], 60)
            s.close()
            self.assertEqual(len(s.encode()), SIZE)
            s = Paired.restore(s.encode())
            kept = {s.ordinal(j + 1) for j in range(FULL, FULL + 20, 2)}
            self.assertEqual(len(kept), 10)
            self.assertIn(181, kept)
            if a in "EPMJ":
                self.assertTrue({169, 172, 175, 178, 181} <= kept)
            for j in range(FULL, FULL + 20, 2):
                end = s.ordinal(j + 1)
                self.assertEqual(s.ordinal(j), end - 3)
                item = trace_pair(s, "c", end, images=True)
                self.assertTrue(item["new"]["image"]["jpeg"])
                self.assertTrue(item["old"]["image"]["jpeg"])
            with self.assertRaises(ValueError):
                s.push(b"", key, mat)

    def test_shared_old_frame(self):
        from script_core.lv_change_dependency import endpoint, SCRATCH

        class Stub:
            rule = "J"

            def ordinal(self, slot):
                return {SCRATCH: 5, SCRATCH + 1: 3}[slot]

            def at(self, i):
                return (i, 0, 0, 1, 1 if i <= 3 else i, 0, 0, 0, 1, 1, 0, 0, i == 0)

        s = Stub()
        self.assertEqual(endpoint(s, [2, 3], 7), SCRATCH + 1)
        s.rule = "P"
        self.assertEqual(endpoint(s, [2, 3], 7), SCRATCH)
