import unittest

import numpy as np

from script.audit_grid_path import grid_mask, selection, spread


class GridTest(unittest.TestCase):
    def test_nested(self):
        for n, w in ((551, 0), (2049, 0), (540, 8)):
            t = np.array(spread(n - w, 192 - w) + list(range(n - w, n)))
            mask = grid_mask(
                t, np.isin(t, spread(n - w, 64 - w) + list(range(n - w, n))), n, w
            )
            z = np.random.default_rng(12).integers(0, 10, 192)
            ids = selection(mask, z)
            for i, m in enumerate(mask):
                want = sorted(np.flatnonzero(m), key=lambda j: (-z[j], j))[:16]
                self.assertEqual(want, ids[i].tolist())
