"""Guards for causal replay, exchangeable controls and report denominators."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from script.report_capacity_curve import report, verify_rotation
from script.run_capacity_curve import ROOT, read, write
from script_core.capacity_curve import rotate, select, subgrids
from script_core.online_retention import spread


class TestCapacityCurve(unittest.TestCase):
    def test_causal_replay(self):
        previous = {name: set() for name in ["k16", "k64", "k192"]}
        for n in [*range(192, 1300), 3000, 4107, 36000]:
            current = spread(n, 192)
            for name, idx in subgrids(n).items():
                self.assertEqual([current[j] for j in idx], spread(n, int(name[1:])))
                sites = {current[j] for j in idx}
                if 192 < n < 1300:
                    self.assertLessEqual(sites, previous[name] | {n - 1})
                previous[name] = sites

    def test_signal_isolation(self):
        n = 3599
        times = spread(n, 192)
        scores = np.random.default_rng(13).normal(size=(8, 192))
        archive = {"uids": list(map(str, range(8))), "scores": scores.tolist()}
        arms, ids = select("foo", n, times, archive)
        for name, keep in subgrids(n).items():
            changed = scores.copy()
            changed[:, list(set(range(192)) - set(keep))] = 1e6
            other, _ = select("foo", n, times, dict(archive, scores=changed.tolist()))
            for uid in ids:
                self.assertEqual(arms[uid][name], other[uid][name])
        self.assertEqual(rotate("foo", list(ids)[::-1]), ids)
        self.assertTrue(all(i != j for i, j in ids.items()))
        self.assertEqual(
            Counter(tuple(r["k192"]) for r in arms.values()),
            Counter(tuple(r["rotated"]) for r in arms.values()),
        )

    def test_synthetic_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "design.json").write_bytes(
                (
                    ROOT / "docs/history/lvbench_manifest/capacity_design.json"
                ).read_bytes()
            )
            key = "demo"
            grids = {k: v for k, v in subgrids(192).items()}
            grids["nested_top"] = list(range(211))
            archive = {"uids": ["1", "2"], "scores": [list(range(192)), [0] * 192]}
            more = {
                "uids": archive["uids"],
                "times": grids["nested_top"],
                "scores": [list(range(211)), [0] * 211],
            }
            data, rot = select(key, 192, list(range(192)), archive, more)
            cases = {uid: {"selections": v} for uid, v in data.items()}
            write(p / "protocol.json", {"questions": 2, "videos": [key]})
            write(p / "cases.json", {key: cases})
            write(
                p / "evaluation.json",
                {
                    i: {
                        "answer": "A",
                        "video": key,
                        "bounds": [200, 201] if i == "1" else None,
                    }
                    for i in data
                },
            )
            write(p / "sources.json", {key: {"grids": grids, "rotation": rot}})
            for i, v in data.items():
                write(
                    p / f"shards/s0/{i}.json",
                    {
                        k: {
                            "times": t,
                            "raw": [1, 0, 0, 0],
                            "image_tokens": len(t) * 84,
                        }
                        for k, t in v.items()
                    },
                )
            result = report([p])
            self.assertEqual(result["short_60s"]["questions"], 1)
            self.assertEqual(result["all"]["metrics"]["nested_top"]["shown"], 1)
            self.assertEqual(result["all"]["metrics"]["k192"]["shown"], 0)
            self.assertEqual(result["all"]["metrics"]["text"]["localized"], 0)
            source = read(p / "sources.json")[key]
            cases["1"]["selections"]["rotated"] = cases["1"]["selections"]["k192"]
            with self.assertRaises(ValueError):
                verify_rotation(cases, source, key)
            with self.assertRaises(ValueError):
                report([p, p])
