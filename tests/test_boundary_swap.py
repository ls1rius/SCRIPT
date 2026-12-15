import unittest

from script.audit_read_timing import measure
from script.read_boundary_swap import summarize
from script_core.boundary_swap import positions


class BoundarySwapTest(unittest.TestCase):
    def test_one_change(self):
        for end in (192, 300, 8000):
            for delay in (30, 60):
                n = end + delay
                seq = [j + 0.5 for j in range(n - 32, n)]
                early, late = positions(seq).values()
                self.assertEqual(early[1:], late[1:])
                self.assertEqual(len(set(early) & set(late)), 15)
                self.assertEqual(early[0] + 1, late[0])
                self.assertEqual(sum(t < end for t in early), int(delay == 30))
                self.assertFalse(any(t < end for t in late))
        with self.assertRaises(ValueError):
            positions(seq[1:])
        with self.assertRaises(ValueError):
            positions([1, 2, *range(4, 34)])

    def test_paired_inference(self):
        data = []
        for i in range(8):
            ok = {"E30_earlier": 1, "E30_later": 0, "M60_earlier": 0, "M60_later": 1}
            data.append(
                {
                    "key": str(i),
                    "ok": ok,
                    "prob": ok,
                    "credit": ok,
                    "answer": "A",
                    "ties": {k: [1 - v] for k, v in ok.items()},
                    "pairs": {"E30": {"distinct": 1}, "M60": {"distinct": 0}},
                }
            )
        val = summarize(data)
        self.assertEqual(val["primary"]["ok"]["net"], 16)
        self.assertEqual(val["primary"]["ok"]["video_sign_flip_p"], 2 / 256)
        self.assertTrue(val["meets_rule"])
        self.assertEqual(val["comparisons"]["M60"]["distinct"], 0)

    def test_interaction_uses_question_and_video(self):
        data = []
        for i in range(8):
            for phase in ("E30", "M60", "L600"):
                ok = {
                    "uniform": int(phase == "E30"),
                    "global": int(phase == "L600"),
                    "last": 0,
                    "local": 0,
                }
                data.append(
                    {
                        "key": str(i // 2),
                        "uid": str(i),
                        "phase": phase,
                        "answer": "A",
                        "hits": ok,
                        "raw": {k: [v, 1 - v, 0, 0] for k, v in ok.items()},
                        "ok": ok,
                        "credit": ok,
                    }
                )
        val = measure(data, ["E30", "M60", "L600"])
        self.assertEqual(val["primary"]["n"], 8)
        self.assertEqual(val["primary"]["videos"], 4)
        self.assertEqual(val["primary"]["net"], 16)
        self.assertEqual(val["primary"]["video_sign_flip_p"], 2 / 16)
        self.assertFalse(val["meets_rule"])
        self.assertEqual(val["contrasts"]["early_vs_M60"]["ok"]["net"], 8)
