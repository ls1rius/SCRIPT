import unittest, json
from script_core.twin_thumbs import *
from script_core.twin_small import MODEL, YUV


class TestThumbs(unittest.TestCase):
    def test_all(self):
        for a in ARMS:
            x = Thumbs(
                "stream",
                a,
                json.dumps(dict(prompts=list(range(33)))).encode(),
                bytes(MODEL),
            )
            for i in range(191):
                x.push(
                    i, bytes([i]) * YUV, bytes([i]) * 96, i // 3 % 4, bytes([i]) * IMAGE
                )
                if i in [0, 2, 7, 126, 128, 129, 184]:
                    x = Thumbs.restore(x.encode())
            with self.assertRaises(ValueError):
                x.query()
            x.close()
            x = Thumbs.restore(x.encode())
            self.assertEqual(x.header[1], 48)
            self.assertEqual(len(x.encode()), SIZE)
            self.assertEqual(
                x.query()[1] is not None,
                any(x.ordinal(j) >= 189 for j in range(COUNT))
                or any(x.core.info(j)[0] >= 189 for j in x.core.slots()),
            )
            for i in range(191):
                meta, data = x.query(i)
                if data:
                    self.assertEqual(meta["evidence"], data[0])
                    self.assertLessEqual(data[0], i)
                    self.assertEqual(data[0] // 3, i // 3)
                else:
                    self.assertEqual(meta["kind"], "unavailable")
            with self.assertRaises(LookupError):
                x.query(191)
