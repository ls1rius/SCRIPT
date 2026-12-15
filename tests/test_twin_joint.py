import unittest
import numpy as np
from script.report_twin_joint import z, fuse
from script.check_twin_blocks import stream


class TestJoint(unittest.TestCase):
    def test_no_vote(self):
        np.testing.assert_equal(z([0.1] * 3), np.zeros(3))
        np.testing.assert_allclose(fuse([2, 1], dict(full=[3, 3]))["full"], [1, -1])
        with self.assertRaises(ValueError):
            z([0, np.nan])

    def test_scale_and_permutation(self):
        a = np.array([0.0, 1.0, 4.0])
        b = np.array([3.0, -1.0, 5.0])
        idx = [2, 0, 1]
        p = fuse(a, dict(full=b))
        q = fuse(10 * a[idx] - 7, dict(full=b[idx] * 2))
        np.testing.assert_allclose(np.array(p["full"])[idx], q["full"])

    def test_first_change_and_partial_tail(self):
        codes = [0, 0, 3, 7, 0, 0, 1, 2, 255]
        labels = [1, 1, 2, 1, 0, 0, 0, 0, 1]
        blocks = list(
            stream(
                (i, i, None, a, bytes([k]))
                for i, (a, k) in enumerate(zip(labels, codes))
            )
        )
        self.assertEqual([v["action"][0] for v in blocks], [2, 4])
        self.assertEqual([v["novel"][0] for v in blocks], [2, 4])
