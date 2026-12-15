import unittest, io
import numpy as np
from PIL import Image
from script_core.lv_change_spare import Spare, HEADER, SIZE
from script_core.lv_change_lazy import BOOK


class SpareTest(unittest.TestCase):
    def test_disjoint(self):
        buf = io.BytesIO()
        Image.new("RGB", (336, 196), "orange").save(buf, "JPEG")
        payload = buf.getvalue()
        mat = np.zeros((64, 768), np.float32)
        for j in range(2):
            for v in range(5):
                mat[(25, 39)[j] + v, j * 5 + v] = 1
        for a in "SX":
            store = Spare("stream", bytes(BOOK), a)
            for i, (x, y) in enumerate(
                [(1, 0), (1, 0), (1, 0), (1, 0), (3, 1), (4, 1), (2, 2), (2, 2)]
            ):
                key = np.ones(768, np.int8)
                key[x] = key[5 + y] = 50
                count = store.push(HEADER.pack(i, len(payload)) + payload, key, mat)
                self.assertEqual(count, int(i == 7))
                store = Spare.restore(store.encode())
            store.close()
            self.assertEqual(len(store.encode()), SIZE)
            self.assertEqual(
                Spare.restore(store.encode()).spare_ids(), [5 if a == "S" else 3]
            )
