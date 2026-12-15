import itertools
import unittest

from script.audit_query_frequency import schedules
from script.check_recent_replica import exact
from script.read_recent_replica import summarize, supported
from script.run_deferred_transfer import CAPS, PHASES, predict, schedule
from script_core.equal_bytes import SMALL
from script_core.recent_defer import choose_area


class TestRecentReplica(unittest.TestCase):
    def test_sign_flip_vs_enumeration(self):
        for d in ([0, 0], [3, -2, 1, 3, -1, 2, 0], [1] * 7, [3, -3]):
            outcomes = [
                sum(i * j for i, j in zip(d, s, strict=True))
                for s in itertools.product((-1, 1), repeat=len(d))
            ]
            self.assertEqual(
                exact(d), sum(abs(x) >= abs(sum(d)) for x in outcomes) / len(outcomes)
            )

    def test_declared_rule(self):
        ok = {"net": 1, "ci_pp": [0.1, 1.0], "video_sign_flip_p": 0.0499}
        self.assertTrue(supported(ok))
        for k, v in [("net", 0), ("ci_pp", [0, 3]), ("video_sign_flip_p", 0.05)]:
            self.assertFalse(supported({**ok, k: v}))

    def test_ties_and_interaction(self):
        tags = {f"{p}_W{w}" for p, _ in PHASES for w in (0, 8, 32) if w or p != "M60"}
        rows = []
        for i, width in enumerate((1, 4, 15, 16)):
            ans = {k: [1] for k in tags}
            ans["E30_W32"] = [0, 1]
            ans["M60_W8"] = [0]
            rows.append(
                {
                    "key": str(i // 2),
                    "width": width,
                    "answer": "A",
                    "ties": ans,
                    "ok": {k: int(0 in v) for k, v in ans.items()},
                    "credit": {k: (0 in v) / len(v) for k, v in ans.items()},
                    "hits": {k: int(0 in v) for k, v in ans.items()},
                    "stored": {k: int(0 in v) for k, v in ans.items()},
                }
            )
        out = summarize(rows)
        self.assertEqual(out["primary"]["net"], 4)
        self.assertEqual(out["primary"]["video_sign_flip_p"], 0.5)
        self.assertFalse(out["supported"])
        self.assertEqual(out["early_minus_60"]["histogram"], {"2": 4})
        self.assertEqual(out["metrics"]["E30_W32_vs_W8"]["priority_range"], [0, 4])
        self.assertEqual(
            out["metrics"]["E30_W32_vs_W8"]["newly_stored"],
            {"n": 4, "read": 4, "net": 4},
        )
        self.assertTrue(all(v == {"n": 1, "net": 1} for v in out["width"].values()))

    def test_survival_priority(self):
        pending = {
            0: (50, True),
            3: (SMALL + 40, False),
            4: (SMALL + 30, False),
            5: (SMALL + 50, False),
            6: (SMALL + 80, False),
            7: (SMALL + 20, False),
        }
        self.assertEqual(choose_area(pending, 7, 8), [0, 6, 5, 7])

    def test_frequency(self):
        seq = dict(schedules(640, 2))
        self.assertEqual(seq, dict(schedules(640, 2)))
        self.assertEqual(seq["random_1"], seq["regular_1"])
        self.assertEqual(seq["end"], {640})
        for w in CAPS:
            drops = schedule(640, w)
            sizes = [(6000, 4500)] * 640
            for gap in [w, 2 * w]:
                pair = predict(sizes, w, seq[f"regular_{gap}"], drops)
                a, b = (r["totals"] for r in pair.values())
                self.assertEqual(a["inputs"], 640)
                if gap == w:
                    self.assertEqual(b["skipped"], 0)
                    self.assertEqual(b["inputs"], 640)
                else:
                    self.assertGreater(b["skipped"], 0)


if __name__ == "__main__":
    unittest.main()
