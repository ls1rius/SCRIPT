import io, unittest
import numpy as np
from PIL import Image
from script_core.lv_change_dependency import Dependency
from script_core.lv_change_lazy import Lazy, BOOK, HEADER, BYTES, TINY


class LazyTest(unittest.TestCase):
    def test_equal_all_prefixes(self):
        s = Lazy("stream", bytes(BOOK))
        ref = Dependency("stream", bytes(BOOK), "J")
        buf = io.BytesIO()
        Image.new("RGB", (336, 196), "blue").save(buf, "JPEG")
        payload = buf.getvalue()
        m = np.zeros((64, 768), np.float32)
        for j, offset in enumerate((25, 39, 53)):
            for v in range(4):
                m[offset + v, 4 * j + v] = 1
        rng = np.random.default_rng(74)
        total = 0
        for i in range(401):
            if i % 3 == 0:
                actions = rng.integers(0, 4, size=3)
            key = np.ones(768, dtype=np.int8)
            key[actions + 4 * np.arange(3)] = 50
            if i % 43 == 42:
                key[40:] = -1
            p = HEADER.pack(i, len(payload)) + payload
            total += s.push(p, key, m)
            ref.push(p, key, m)
            self.assertEqual(s.encode()[4:], ref.encode()[4 : -2 * TINY])
            if i % 39 == 2:
                s = Lazy.restore(s.encode())
        self.assertLess(total, 401)
        self.assertGreater(s.info[2], 10)
        s.close()
        ref.close()
        self.assertEqual(len(s.encode()), BYTES)
        self.assertEqual(
            Lazy.restore(s.encode()).encode()[4:], ref.encode()[4 : -2 * TINY]
        )
        with self.assertRaises(ValueError):
            s.push(p, key, m)
