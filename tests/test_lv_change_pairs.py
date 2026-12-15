import unittest, io, json
from PIL import Image
import numpy as np
from script_core.lv_mixed import BOOK, SIZE, HEADER
from script_core.lv_change_pairs import Paired, ARMS, FULL, trace_pair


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
                if i % 11 == 1:
                    s = Paired.restore(s.encode())
            self.assertEqual(s.info[2], 60)
            s.close()
            self.assertEqual(len(s.encode()), SIZE)
            s = Paired.restore(s.encode())
            for j in range(10):
                end = 4 + 3 * (50 + j)
                ix = FULL + 2 * j
                self.assertEqual(s.ordinal(ix + 1), end)
                self.assertEqual(s.ordinal(ix), end - {"H": 3, "T": 2, "R": 1}[a])
                item = trace_pair(s, "c", end, images=True)
                self.assertTrue(item["new"]["image"]["jpeg"])
                if a == "H":
                    self.assertTrue(item["old"]["image"]["jpeg"])
            with self.assertRaises(ValueError):
                s.push(b"", key, mat)
