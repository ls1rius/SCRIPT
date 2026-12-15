import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from test_lv_journal import packet, book
from script_core.lv_context import Context, Local, COUNT, ROOM, TOTAL, SIZE


class ContextTest(unittest.TestCase):
    def test_resume_and_replace(self):
        for length in (1, 7, 8, 1811):
            s = Context("test", book())
            f = Local("test", book(), "F")
            mat = s.matrix()
            rng = np.random.default_rng(3)
            x = rng.integers(-127, 128, (length, 768), dtype=np.int8)
            for i, v in enumerate(x):
                p = packet(i)[:ROOM] + v.tobytes()
                s.push(p, mat)
                f.push(p, mat)
                if i in (0, 6, 7, 1216, 1527):
                    s = Context.restore(s.encode())
            s.close()
            f.close()
            self.assertEqual(len(s.encode()), TOTAL)
            self.assertEqual(s.encode()[:SIZE], f.encode())
            for j in range(min(COUNT, (length + 7) // 8)):
                i = s.images.info(j)[0]
                v = x[i + 1 : i + 8]
                expected = np.packbits((v.sum(0) if len(v) else x[i]) >= 0)
                self.assertEqual(
                    s.images.tags[96 * j : 96 * j + 96], expected.tobytes()
                )
