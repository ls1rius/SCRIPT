import unittest

import numpy as np

from script.report_inverse_donor import analyze, effects
from script.run_inverse_donor import reverse_jobs, rotate


class InverseDonorTest(unittest.TestCase):
    def test_direction(self):
        for n in (2, 3, 5):
            g = {
                str(j): {"views": {"mid": list(range(j, j + 16))}, "prompt": str(j)}
                for j in range(n)
            }
            z = reverse_jobs("v", g, "mid")
            for prev, u in rotate("v", list(g)).items():
                self.assertEqual(
                    z["mid_" + u],
                    {"views": {"inverse": g[prev]["views"]["mid"]}, "prompt": u},
                )

    def test_contrast(self):
        stats = effects(np.array([4]), np.array([1]), np.array([-2]))
        self.assertEqual(stats["inverse_interaction"][0], 6)
        self.assertEqual(stats["twice_average_interaction"][0], 9)

    def test_half_unit(self):
        z = {
            "compact": 1,
            "mid": 0,
            "donor_compact": 0,
            "donor64": 1,
            "inv_compact": 0,
            "inv_mid": 0,
        }
        stats = analyze(["x", "y"], [{"ok": z}, {"ok": z}], "ok")
        a = stats["average_interaction"]
        self.assertEqual(a["net"], 3)
        self.assertEqual(a["ci"], [150, 150])
        self.assertEqual(a["p"], 0.5)
