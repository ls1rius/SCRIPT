import unittest

from script_core.untimed_order import untimed_content


class UntimedTest(unittest.TestCase):
    def test_no_timing(self):
        x = untimed_content(8, "Question at 17 seconds?")
        self.assertEqual(x[-1]["text"], "Question at 17 seconds?")
        self.assertEqual([d["type"] for d in x[1:-1]], ["text", "image"] * 8)
        words = " ".join(d.get("text", "") for d in x[:-1])
        self.assertNotRegex(words, r"\d|second|order|chronolog")
        with self.assertRaises(ValueError):
            untimed_content(0, "Question")
