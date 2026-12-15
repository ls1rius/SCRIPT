import unittest
import numpy as np
from script.report_twin_luma_history import simulate, evaluate
from script_core.twin_luma_history import ARMS


class TestControls(unittest.TestCase):
    def test_marginal(self):
        rng = np.random.default_rng(1412)
        for n in (15, 43, 89, 122):
            log = []
            starts = []
            for i in range(n):
                jump = int(rng.integers(8))
                if i == 0 or jump > 5:
                    begin = i
                starts.append(begin)
                log.append((i, jump, 0, i + 1 - begin))
            for a in ARMS:
                keep = []
                for lo in range(0, n, 4):
                    end = min(n, lo + 4)
                    chosen = lo
                    for j in range(lo + 1, end):
                        if a[0] == "N" and log[j][1] > log[chosen][1]:
                            chosen = j
                        if a[0] == "B" and starts[chosen] != chosen and starts[j] == j:
                            chosen = j
                    keep.append(chosen)
                    if len(keep) > 5:

                        def cost(x):
                            sites = [v for v in keep if v != x]
                            cover = sum(
                                any(starts[j] <= v <= j for v in sites)
                                for j in range(end)
                            )
                            blocks = [0] + [v // 4 for v in sites]
                            return (
                                -cover if a[1] == "W" else 0,
                                sum((q - p) ** 2 for p, q in zip(blocks, blocks[1:])),
                                -x,
                            )

                        keep.remove(min(keep[:-1], key=cost))
                self.assertEqual(simulate(log, a, 5), keep)

    def test_label_return(self):
        v, idx = evaluate(
            [0, 2, 5], [0, 0, 0, 3, 3, 3], [0, 1, 1, 1, 1, 5], [(0, 1)], list(range(6))
        )
        self.assertEqual(idx, [0, 0, 2, None, None, 5])
        self.assertEqual(
            [v[x] for x in ("aligned", "cross", "missing", "covered")], [3, 1, 2, 1]
        )
