import unittest

import numpy as np

from script.audit_codec_switch import argmaxes, js, probability, switches


class CodecSwitchTest(unittest.TestCase):
    def test_single_change(self):
        z = np.array([[[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]]], float)
        pred = argmaxes(z)
        r = switches(pred, np.array([0]), probability(z))
        self.assertTrue((r["selection"][0] == 2).all())
        self.assertTrue((r["selection"][1] == 0).all())
        self.assertTrue((r["display"][0] == 0).all())
        self.assertTrue((r["display"][2] == 0).all())
        self.assertTrue((r["selection"][2] > 0).all())

    def test_shared_rule(self):
        z = np.zeros((2, 4, 4))
        p = argmaxes(z)
        self.assertEqual(p.shape, (2, 24, 4))
        self.assertEqual(np.bincount(p[0, :, 0]).tolist(), [6, 6, 6, 6])
        self.assertTrue((p == p[:, :, :1]).all())
        with self.assertRaises(ValueError):
            argmaxes(z[:, :, :3])

    def test_symmetry(self):
        p = probability(np.array([[2, 5, 8, 3]]))
        q = probability(np.array([[8, 1, 0, 0]]))
        self.assertAlmostEqual(float(js(p, q)[0]), float(js(q, p)[0]))
        self.assertLess(float(js(p, q)[0]), np.log(2))
