"""Independent check of the matched positions, template token lengths and clustered tests."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.read_jitter import HEADER, RecentKey8, load, read, reader, write
from script_core.untimed_order import untimed_content


def lengths(tokenizer, prompt, times, hide):
    if hide:
        content = untimed_content(16, prompt)
        assert [el["text"] for el in content[1:-1:2]] == ["Frame:"] * 16
    else:
        content = [
            {
                "type": "text",
                "text": "These 16 frames are from a single video in chronological order. Times are in seconds. ",
            }
        ]
        for t in times:
            content.extend(
                [{"type": "text", "text": f"Frame at {t:.3f}s:"}, {"type": "image"}]
            )
        content.append({"type": "text", "text": prompt})
    message = [
        {
            "role": "system",
            "content": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
        },
        {"role": "user", "content": content},
    ]
    ids = tokenizer.apply_chat_template(
        message, tokenize=True, add_generation_prompt=True
    )
    assert ids.count(tokenizer.convert_tokens_to_ids("<|image_pad|>")) == 16
    return len(ids) - 16 + 1344


def check(root, prepare=False):
    meta = read(root / "meta.json")
    if prepare:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(reader.MODEL_7B, local_files_only=True)
        expected = {}
    else:
        expected = read(root / "token_lengths.json")
        report = read(root / "report.json")
        rows = {r["uid"]: r for r in report["rows"]}
        assert report["complete"] and set(rows) == set(expected) == set(meta)
    base = ROOT / read(root / "design.json")["source"]
    groups, prompts, gold, _ = load(base)
    source = {
        k: base / p / "gpu-32/shards/s0" for p, group in groups.items() for k in group
    }
    eligible = {
        u
        for group in groups.values()
        for c in group.values()
        for u, q in c["asks"].items()
        if q["start"] - gold[u]["bounds"][1] >= 3
    }
    assert set(meta) == eligible
    seen = set()
    byvideo = defaultdict(Counter)
    ranks = Counter()
    for folder in sorted(root.glob("part-*")):
        reader.clean.verify(folder)
        for file in [
            "script_core/untimed_order.py",
            "script/run_reader_32b.py",
            "script/read_prefix_delay.py",
        ]:
            assert reader.sha(folder / "runtime" / file) == reader.sha(ROOT / file)
        for k, tasks in read(folder / "cases.json").items():
            original = read(source[k] / (k + ".json"))["rows"]
            for u, q in tasks.items():
                assert (
                    u not in seen
                    and gold[u]["video"] == k
                    and prompts[k][u]["prompt"] == q["prompt"]
                )
                seen.add(u)
                y = "ABCD".index(gold[u]["answer"])
                lo, e = gold[u]["bounds"]
                info = original[u]["R0"]
                n = info["n"]
                bank = RecentKey8.restore((source[k] / k / f"{n}.bin").read_bytes(), 32)
                ts = np.array(
                    [HEADER.unpack_from(v)[0] / 1000 for v in bank.entries.values()]
                )
                order = np.argsort(-np.array(info["scores"]), kind="stable")
                context = sorted(
                    [float(t) for t in ts[order] if not lo <= t < e + 3][:15]
                )
                idx = meta[u]["rank"]
                ranks[idx] += 1
                selections = q["selections"]
                assert len(selections) == 8
                if prepare:
                    expected[u] = {}
                else:
                    raw = read(folder / "shards/s0" / f"{u}.json")
                    assert set(raw) == set(selections)
                for a, seq in selections.items():
                    assert seq == sorted(set(seq)) and len(seq) == 16 and seq[-1] < n
                    assert seq[:idx] + seq[idx + 1 :] == context and int(
                        seq[idx]
                    ) == e - 1 + int(a[1])
                    assert seq == selections["T" + a[1]]
                    hide = a[0] == "U"
                    if prepare:
                        expected[u][a] = lengths(tok, q["prompt"], seq, hide)
                    else:
                        z = raw[a]
                        assert (
                            z["times"] == seq
                            and z["tokens"] == expected[u][a]
                            and z["untimed"] == hide
                        )
                        ok = int(np.argmax(z["raw"]) == y)
                        assert rows[u]["ok"][a] == ok
                        byvideo[k][a] += ok
                for t in {t for seq in selections.values() for t in seq}:
                    v = bank.entries[int(t)]
                    stamp, size = HEADER.unpack_from(v)
                    assert (
                        stamp / 1000 == t
                        and (folder / "data" / k / f"{stamp}.jpg").read_bytes()
                        == v[8 : 8 + size]
                    )
                assert len({expected[u]["U" + str(i)] for i in range(4)}) == 1
    assert seen == eligible
    print(len(seen), ranks)
    if prepare:
        write(root / "token_lengths.json", expected)
        return

    def delta(c, a):
        return c[a + "0"] - c[a + "1"] - c[a + "2"] + c[a + "3"]

    checks = {}
    for tag in ["U", "T", "display"]:
        diffs = [
            delta(c, tag) if tag != "display" else delta(c, "T") - delta(c, "U")
            for c in byvideo.values()
        ]
        z = report["tests"][tag]["ok"]
        assert sum(diffs) == z["net"] and exact(diffs) == z["video_sign_flip_p"]
        checks[tag] = {
            "net": sum(diffs),
            "p": exact(diffs),
            "drop_one": [sum(diffs) - max(diffs), sum(diffs) - min(diffs)],
        }
    assert len(byvideo) == report["videos"] and len(seen) * 8 == report["calls"]
    write(
        root / "verified.json",
        {
            "complete": True,
            "at": reader.now(),
            "n": len(seen),
            "ranks": ranks,
            "tests": checks,
        },
    )
    print(checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    check(a.out.resolve(), a.prepare)
