"""Small matched CPU-only replication using the same letter scoring method."""

from pathlib import Path
import sys, os, re, time, hashlib, resource

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_twin_time_pin import read, write, reader, start, INFO, YUV, rgb
from script_core import reader_calibration as rc
from PIL import Image


class CPUReader(reader.Reader32):
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        self.torch = torch
        torch.set_num_threads(8)
        self.processor = AutoProcessor.from_pretrained(
            reader.MODEL_7B, local_files_only=True
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            reader.MODEL_7B,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cpu"},
            local_files_only=True,
        ).eval()
        assert all(p.device.type == "cpu" for p in self.model.parameters())
        tok = self.processor.tokenizer
        rc.LETTERS = "ABCDEF"
        self.prefix, self.all_letters = rc.letter_token_ids(
            lambda s: tok.encode(s, add_special_tokens=False)
        )
        self.pad = tok.convert_tokens_to_ids("<|image_pad|>")


def run(d):
    assert (
        reader.sha(d / "cpu_design.json")
        == "875ecf738257d1f0ec39e61f86ec64263bf9ba5faf8459309bc367f45e0aba18"
    )
    cfg = read(d / "cpu_design.json")
    assert reader.sha(d / "pins.json") == cfg["pins"]
    hashes = read(d / "pins.json")
    base = ROOT / read(d / "pin_design.json")["linked"]
    cases = read(base / "7b/cases.json")
    jobs = {}
    for k, c in cases.items():
        if not re.search(r"\b(start|beginning)\b", c["question"].lower()):
            continue
        path = d / "pins" / k
        assert reader.sha(path) == hashes[k]
        with path.open("rb") as f:
            assert f.read(1) == b"Z"
            peaks = []
            for j in (0, 2, 4):
                f.seek(start(j))
                i, _, _, v = INFO.unpack(f.read(INFO.size))
                peaks.append((-v, i, j))
        top = [(i, j) for _, i, j in sorted(peaks)]
        z = [(0, 9), next(t for t in top if t[0])]
        jobs[k] = dict(
            question=c["question"],
            options=c["options"],
            arms=dict(L=sorted(top[:2]), Z=z, R=z[::-1], O=sorted(top)[:2]),
        )
    assert len(jobs) == 22
    write(d / "cpu_inputs.json", jobs)
    model = CPUReader()
    folder = d / "cpu_scores"
    folder.mkdir(exist_ok=True)
    for index, (k, j) in enumerate(jobs.items()):
        dest = folder / (k + ".json")
        if dest.exists():
            assert list(read(dest)) == list(j["arms"])
            continue
        prompt = (
            j["question"]
            + "\n"
            + "\n".join(f"{l}. {o}" for l, o in zip(rc.LETTERS, j["options"]))
        )
        final = dict(
            head="Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
            prompts=[prompt],
            untimed_frames=True,
        )
        model.letters = model.all_letters[: len(j["options"])]
        outputs = {}
        for a, pair in j["arms"].items():
            images = []
            with (d / "pins" / k).open("rb") as f:
                for i, pos in pair:
                    f.seek(start(pos))
                    assert INFO.unpack(f.read(INFO.size))[0] == i
                    images.append(Image.fromarray(rgb(f.read(YUV))))
            t = time.monotonic()
            out = model.letters_of(final, [], images)
            out.update(
                seconds=time.monotonic() - t,
                hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im in images],
            )
            assert out["image_tokens"] == 168
            if not index and a == "L":
                check = model.letters_of(final, [], images)
                assert check["raw"] == out["raw"]
            outputs[a] = out
        write(dest, outputs)
        write(
            d / "cpu_progress.json",
            dict(
                done=index + 1,
                at=reader.now(),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
        print(index + 1, k, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
