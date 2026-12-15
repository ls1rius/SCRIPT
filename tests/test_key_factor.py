import itertools
import unittest

from script.read_key_factor import ARMS, assign, summarize


class TestFactor(unittest.TestCase):
    def test_deduplication(self):
        options = [list(range(i, i + 16)) for i in range(5)]
        known = {
            a: {"times": v}
            for a, v in zip(["i1", "m4", "short"], options[:3], strict=True)
        }
        for x, y in itertools.product(options, repeat=2):
            choices = {"i1": options[0], "m4": options[1], "i4": x, "m1": y}
            new, refs = assign(known, choices)
            self.assertEqual(
                len(new), len({tuple(z) for z in (x, y) if z not in options[:3]})
            )
            for a in ARMS:
                name = refs[a]
                frames = new[name] if name in new else known[name]["times"]
                self.assertEqual(frames, choices[a])
        self.assertRaises(ValueError, assign, known, dict(choices, i1=options[1]))
        self.assertRaises(ValueError, assign, known, dict(choices, i4=[1] * 16))

    def test_interaction(self):
        rows = [
            {
                "key": k,
                "scores": {
                    a: {"accuracy": int(a == "m4"), "credit": 0.5 * int(a == "m4")}
                    for a in ARMS
                },
            }
            for k in ["v", "w"]
        ]
        result = summarize(rows)
        self.assertEqual(result["accuracy"]["interaction"]["ci"], [100.0, 100.0])
        self.assertEqual(result["credit"]["batch_avg"]["mean"], 25.0)
        self.assertEqual(result["accuracy"]["codec_avg"]["mean"], 50.0)
