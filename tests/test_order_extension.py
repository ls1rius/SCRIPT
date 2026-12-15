import unittest

from script.fetch_order_extension import split
from script_core.early_memory import advance
from script_core.order_extension import States, indices


class TestExtension(unittest.TestCase):
    def test_duplicate(self):
        rows = [
            {"pair_id": str(i), "question": q}
            for i, q in enumerate(["Old?", "fresh!", "Old", "Fresh", "New"])
        ]
        self.assertEqual(split(rows, {"0"}), (["1", "4"], ["2", "3"]))

    def test_slots(self):
        s = States(2)
        with self.assertRaises(ValueError):
            s.finish()
        greedy = []
        for i in range(513):
            s.push(i * 0.25, i.to_bytes(2, "little"))
            greedy = advance(greedy, i + 1)
            if i >= 15:
                meta, v = s.finish()
                for k, expected in indices(i + 1, greedy).items():
                    self.assertEqual(
                        [int.from_bytes(v[j], "little") for j in meta["arms"][k]],
                        expected,
                    )
                    self.assertEqual(
                        [meta["times"][j] for j in meta["clock"][k]],
                        [j * 0.25 for j in sorted(expected)],
                    )
