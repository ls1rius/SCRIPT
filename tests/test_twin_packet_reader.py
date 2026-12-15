import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from script.report_twin_packet_reader import effects
from script.run_twin_packet_reader import make_case, validate
from script_core.twin_pool import SHAPE, YUV


class PacketReaderTest(unittest.TestCase):
    def test_change(self):
        ref = np.zeros((8, *SHAPE), dtype=np.uint8)
        x = ref.copy()
        x[3, 1, 2, 0] = 255
        r = {
            "changed": 1,
            "errors": [0] * 3 + [255] + [0] * 4,
            "peak": 10000,
            "codes": [45] * 8,
            "digest": hashlib.sha256(x).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.npy"
            np.save(p, x)
            with self.assertRaises(AssertionError):
                validate(r, ref, p, True)
            r["codes"][3] = -YUV
            np.testing.assert_array_equal(validate(r, ref, p, True), x)
            r["errors"][3] = 1
            with self.assertRaises(AssertionError):
                validate(r, ref, p, False)

    def test_order(self):
        z = make_case(
            {
                "times": list(range(12)),
                "arms": {"EN": [0, 1, 2, 3, 4, 7, 8, 10]},
                "question": "a",
                "options": ["n", "y"],
            }
        )
        self.assertEqual(z["times"][-1], 10)
        self.assertEqual(z["arms"]["B"], [0, 6, 5, 4, 3, 2, 1, 7])

    def test_contrast(self):
        x = {a + b: float(a == "A" and b == "B") for a in "EFPA" for b in "NB"}
        y = effects(x)
        self.assertEqual(y["PA_order"], 1)
        self.assertEqual(y["PE_order"], 0)
        self.assertEqual(y["FA_B"], -1)
