"""The last partial epoch contributes one real pair, never a placeholder."""

import unittest
from script_core.twin_local import Local, MODES, YUV
from script.report_twin_local import schedules


class ShortBranches(unittest.TestCase):
    def test_all_prefixes(self):
        values = [(j * j + 11 * j) % 247 for j in range(66)]
        jumps = [abs(a - b) * 336 * 196 for a, b in zip(values, values[1:])]
        for mode in MODES:
            x = Local(mode)
            ids = []
            for i, v in enumerate(values):
                w = x.push(i / 4, bytes([v]) * YUV)
                if w is not None:
                    ids.append(w)
                z = Local.restore(x.data)
                last = z.close()
                y = Local.restore(z.data)
                trace = ids + ([] if last is None else [last])
                self.assertEqual(y.header[4], (i + 15) // 16)
                self.assertEqual(trace, schedules(jumps[:i])[mode])
                if i <= 16:
                    with self.assertRaises(ValueError):
                        y.plan()
                else:
                    expected = (
                        sorted(trace[:-1], key=lambda j: -jumps[j])[:2] + trace[-1:]
                    )
                    self.assertEqual(
                        sorted(r[0] for r, _ in y.read("PL")),
                        sorted(sorted(expected, key=lambda j: -jumps[j])[:2]),
                    )
