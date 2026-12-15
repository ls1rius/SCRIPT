"""Smoke-test mixed legacy and nested video states without loading a GPU model."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from script.audit_long_memory import bank
from script.diagnose_long_memory import diagnose
from script.report_long_memory import report
from script.run_long_reader import ROOT, prepare, read, reader, write
from script_core.long_memory import Memory, choose, load
from script_core.nested_memory import NestedMemory
from script_core.variable_memory import ByteMemory, packet


def prepare_states(series, key, nested):
    out = series / "states" / key
    out.mkdir(parents=True)
    raw = Memory(False)
    compressed = Memory(True)
    variable = ByteMemory(False)
    extra = NestedMemory()
    for i in range(230):
        image = Image.new("RGB", (336, 196), (i, 0, 0))
        ms = i * 1000
        buf = packet(image, ms)
        raw.push(image, ms)
        compressed.push(image, ms)
        variable.push(buf)
        extra.push(buf)
    raw.save(out / "raw.bin")
    compressed.save(out / "compressed.bin")
    for name in ["time", "novel"]:
        variable.save(out / (name + ".bin"))
    meta = {
        "key": key,
        "samples": 230,
        "seconds": 230,
        "hashes": {p.name: reader.sha(p) for p in out.glob("*.bin")},
    }
    if nested:
        path = out / "nested.mem"
        extra.save(path)
        meta["nested"] = {"sha256": reader.sha(path)}
    write(out / "metadata.json", meta)


def write_fixture(root, key, uid, expected):
    folder = root / "shards/s0"
    state = root / "states" / key
    raw = bank(state / "raw.bin")
    times = load(state / "compressed.bin", True)[1]
    scores = np.arange(len(times), dtype=float)
    selection = choose(scores, times)
    choices = {"raw16": raw, "compressed": raw, "text": []}
    extra_times = []
    for arm, idx in selection.items():
        choices[arm] = [times[j] for j in idx]
    write(
        folder / f"{key}.retrieval.json", {"scores": [scores.tolist()], "uids": [uid]}
    )
    if uid in read(root / "diagnostic.json"):
        choices["ref16"] = [times[j] for j in read(root / "diagnostic.json")[uid]]
    for name in expected:
        extra_times = list(range(230))
        arr = list(range(230))
        choices[name] = choose(arr, extra_times)["strat"]
        write(
            folder / f"{key}.{name}.retrieval.json",
            {"uids": [uid], "scores": [arr], "times": extra_times},
        )
    write(
        folder / f"{uid}.json",
        {
            arm: {"raw": [0, -1, -2, -3], "times": t, "image_tokens": len(t) * 84}
            for arm, t in choices.items()
        },
    )


class MixedBatch(unittest.TestCase):
    def test_nested_subset(self):
        with tempfile.TemporaryDirectory() as folder:
            s = Path(folder)
            records = []
            for key, uid, region in [
                ("old", "1", "None-None"),
                ("new", "2", "00:15-00:16"),
            ]:
                prepare_states(s, key, key == "new")
                records.append(
                    {
                        "key": key,
                        "qa": [
                            {
                                "uid": uid,
                                "question": "Which? (A) a (B) b (C) c (D) d",
                                "answer": "A",
                                "question_type": ["test"],
                                "time_reference": region,
                            }
                        ],
                    }
                )
            (s / "lv.jsonl").write_text("\n".join(map(json.dumps, records)))
            shutil.copyfile(
                ROOT / "docs/history/lvbench_manifest/nested-study.json",
                s / "nested-study.json",
            )
            out = s / "run"
            prepare(s, ["old", "new"], out)
            self.assertEqual(read(out / "protocol.json")["nested_keys"], ["new"])
            self.assertIn("states/new/nested.mem", read(out / "frozen_hashes.json"))
            write_fixture(out, "old", "1", ["time", "novel"])
            write_fixture(out, "new", "2", ["time", "novel", "nested"])
            result = report([out])
            write(out / "report.json", result)
            self.assertEqual(result["all"]["metrics"]["strat"]["n"], 2)
            self.assertEqual(result["all"]["metrics"]["nested"]["n"], 1)
            self.assertEqual(result["all"]["comparisons"][-1]["n"], 1)
            self.assertEqual(diagnose([out])["short_60s"]["nested"]["total"]["n"], 1)
            p = out / "shards/s0/2.json"
            invalid = read(p)
            invalid["nested"]["times"][0] = -1
            write(p, invalid)
            with self.assertRaises(ValueError):
                diagnose([out])
