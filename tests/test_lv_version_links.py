import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_lv_journal import packet, book
from script_core.lv_journal import Journal
from script_core.lv_version_links import resolve


class Links(unittest.TestCase):
    def test_retained_and_reverted(self):
        s = Journal("clip", book())
        m = s.matrix()
        for i in range(1200):
            v = 1 if i < 300 or i >= 302 else 2
            s.push(packet(i, v), m)
        s.close()
        self.assertIsNone(resolve(s, "h4", 0)["image"])
        self.assertEqual(resolve(s, "h4", 1)["image"]["ordinal"], 0)
        live = {s.images.info(i)[0] for i in range(152)}
        for i in (299, 300, 301, 302, 303, 304, 305, 312, 340):
            info = resolve(s, "h4", i)
            valid = [
                k
                for k in live
                if info["valid_from"] - 1 <= k <= i
                and (1 if k < 300 or k >= 302 else 2) == int(info["value"])
            ]
            self.assertEqual(
                info["image"] and info["image"]["ordinal"], max(valid, default=None)
            )
        self.assertIsNone(resolve(s, "h4", 303)["image"])
        self.assertIsNotNone(resolve(s, "h4", 299)["image"])
