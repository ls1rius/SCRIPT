"""One-image selector, paired coverage and cross-model sensitivity checks."""

import itertools
import unittest

import numpy as np

from script.audit_entity_retrieval import stratify
from script.check_missed_evidence import exact, votes
from script.report_frame_relevance import evaluate
from script.report_missed_large import combine, subgroup_diff
from script.run_frame_relevance import prompt
from script_core.frame_relevance import select, standardize


class RelevanceTests(unittest.TestCase):
    def test_rank(self):
        idx = np.arange(192, dtype=float)
        logits = np.zeros((192, 2))
        logits[0, 0] = 3
        r = select(idx, logits)
        self.assertEqual(r["fused"][0], 0)
        self.assertEqual(r["top32"], r["raw"])
        self.assertEqual(r["one"], r["raw"][:15] + [0])
        self.assertEqual(r["vlm"][:3], [0, 1, 2])
        self.assertEqual(r["late"][:3], [0, 191, 190])
        self.assertTrue(np.all(standardize(idx * 0) == 0))
        self.assertEqual(r, select(3 * idx - 11, 7 * logits + 4))

    def test_prompt(self):
        stem = "What is next to the bench?"
        self.assertIn(stem, str(prompt(stem)))
        for text in ("", "Time 09:31", "test (A) option", "<|assistant|>"):
            with self.assertRaises(ValueError):
                prompt(text)
        with self.assertRaises(ValueError):
            select(np.arange(192), np.zeros((191, 2)))
        with self.assertRaises(ValueError):
            standardize(np.full(192, np.nan))

    def test_donor_unannotated(self):
        jobs = {"a": ["1", "2", "3"]}
        output = {
            str(i + 1): {"choices": {"raw": list(range(16 * i, 16 * i + 16))}}
            for i in range(3)
        }
        r, p = evaluate(jobs, output, {"1": [0, 1], "2": [16, 17], "3": None})
        self.assertEqual(len(r), 2)
        self.assertEqual(p[0]["raw"], 1)
        self.assertEqual(r[0]["raw"]["donor"], 0)
        output["3"] = output["1"]
        r, _ = evaluate(jobs, output, {"1": [0, 1], "2": [16, 17], "3": None})
        self.assertEqual(r[0]["raw"]["donor"], 0.5)

    def test_subgroups(self):
        keys = np.array(list("aabbccdd"))
        mask = np.array([True, False] * 4)
        x = np.zeros((8, 3, 25), int)
        x[mask, 0, :12] = 1
        y = x.copy()
        y[mask, 0] = 1
        self.assertEqual(subgroup_diff(keys, x, mask)["ci"], [50, 50])
        self.assertEqual(combine(keys, x, y, mask)["difference"]["mean_rule"]["pp"], 25)
        self.assertEqual(
            stratify(keys, mask, x[:, 0] - x[:, 1])["difference"]["difference"], 50
        )
        with self.assertRaises(ValueError):
            subgroup_diff(keys, x, mask | ~mask)

    def test_votes(self):
        self.assertEqual(
            sum(votes({"original": [2, 2, 2, 1], "projected": [2, 3, 2, 4]}, 1)), 9
        )
        z = [1, -2, 0, 3, 4]
        self.assertEqual(
            exact(z),
            sum(
                abs(sum(i * j for i, j in zip(z, row, strict=True))) >= abs(sum(z))
                for row in itertools.product([1, -1], repeat=len(z))
            )
            / 32,
        )
