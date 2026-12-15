import hashlib
import unittest
from unittest.mock import patch

from PIL import Image

from script_core.long_memory import Memory
from script_core.online_retention import spread
from script_core.transition_memory import TransitionMemory, phase


class Transitions(unittest.TestCase):
    def test_exact_first(self):
        bank = TransitionMemory("abc")
        ref = Memory(True)
        for t in range(777):
            image = Image.new("RGB", (336, 196), (t % 256, 55, 126))
            bank.push(image, t * 1000)
            ref.push(image, t * 1000)
        self.assertEqual(bank.serialize("first")[4:], b"".join(ref.slots.values()))

    def test_selection(self):
        key = "fixture"
        bank = TransitionMemory(key)
        images = [Image.new("RGB", (336, 196), (v, v, v)) for v in [0, 0, 255, 255]]
        with patch(
            "script_core.transition_memory.encode", side_effect=lambda image, t: t
        ):
            for t in range(3271):
                bank.push(images[t % 4], t)
                if t < 768:
                    continue
                support = spread(t + 1, 192)
                self.assertEqual(list(bank.records["first"].values()), support)
                for j in support:
                    block = j // 4
                    i = phase(key, block)
                    self.assertEqual(
                        bank.records["phase"][block], j + i if j and j + i <= t else j
                    )
                    self.assertEqual(bank.records["high"][block], j)
                    self.assertEqual(
                        bank.records["low"][block], j + int(bool(j and j < t))
                    )
        self.assertEqual(
            phase(key, 8),
            int(hashlib.sha256(b"transition-lv-v1/fixture/8").hexdigest(), 16) % 4,
        )

    def test_freeze_and_collect(self):
        import json
        import shutil
        import tempfile
        from pathlib import Path

        from script.continue_transitions import aggregate
        from script.run_transition_reader import MODES, ROOT, prepare, reader, write
        from script_core.long_memory import load

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            series = base / "series"
            study = base / "study"
            original = series / "states" / "foo"
            dest = study / "states" / "foo"
            dest.mkdir(parents=True)
            original.mkdir(parents=True)
            shutil.copyfile(
                ROOT / "docs/history/lvbench_manifest/transition_design.json",
                study / "design.json",
            )
            meta = {"samples": 780, "key": "foo", "archive": "005", "seconds": 779.9}
            state = TransitionMemory("foo")
            raw = Memory(False)
            for t in range(780):
                im = Image.new("RGB", (336, 196), ((t % 3) * 80, 0, 0))
                state.push(im, t * 1000)
                raw.push(im, t * 1000)
            raw.save(original / "raw.bin")
            (original / "compressed.bin").write_bytes(state.serialize("first"))
            write(
                original / "metadata.json",
                {
                    **meta,
                    "hashes": {x.name: reader.sha(x) for x in original.glob("*.bin")},
                },
            )
            hashes = {"first": reader.sha(original / "compressed.bin")}
            sim = {}
            scores = {}
            for arm in MODES:
                file = dest / (arm + ".bin")
                file.write_bytes(state.serialize(arm))
                hashes[arm] = reader.sha(file)
                times = load(file, True)[1]
                sim[arm] = {"times": times, "scores": [list(range(192))]}
                scores[arm] = {
                    "times": times[-16:],
                    "raw": [1, 0, 0, 0],
                    "image_tokens": 1344,
                }
            write(dest / "meta.json", {**meta, "short": False, "hashes": hashes})
            (series / "lv.jsonl").write_text(
                json.dumps(
                    {
                        "key": "foo",
                        "qa": [
                            {
                                "uid": "1",
                                "question": "Test? (A) a (B) b (C) c (D) d",
                                "answer": "A",
                                "question_type": [],
                                "time_reference": "00:01-00:03",
                            }
                        ],
                    }
                )
                + "\n"
            )
            root = base / "run"
            prepare(series, study, ["foo"], root)
            reader.clean.verify(root)
            folder = root / "shards/s0"
            folder.mkdir(parents=True)
            write(folder / "foo.retrieval.json", {"uids": ["1"], "banks": sim})
            write(folder / "gate.json", {"delta": 0.0})
            write(folder / "1.json", scores)
            self.assertEqual(aggregate([root])["all"]["metrics"]["phase"]["ok"], 1)
