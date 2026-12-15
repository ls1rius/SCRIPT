"""Replay the production-facing read API with archived CLIP similarities."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import Key8, read, reader, write
from script_core.compact_reader import read_compact


def check(root):
    reader.clean.verify(root)
    assert read(root / "report.json")["complete"]
    source = Path(read(root / "protocol.json")["source"])
    reader.clean.verify(source / "gpu")
    timed = read(root / "cases.json")
    total = clocks = frames = 0
    for j in range(3):
        part = source / f"part-{j}"
        reader.clean.verify(part)
        for key, qs in read(part / "queries.json").items():
            bank = Key8.restore((part / "banks" / key).read_bytes())
            slots = bank.times()
            rgb = [bank.image(i).tobytes() for i in range(192)]
            mat = bank.matrix()
            scores = read(source / "gpu/shards/s0" / (key + ".json"))
            assert scores["uids"] == list(qs) and scores["times"] == slots
            for i, (u, q) in enumerate(qs.items()):
                exact = u in timed.get(key, {})
                clocks += int(exact)
                called = []

                def cached(
                    stem, vectors, q=q, mat=mat, called=called, scores=scores, i=i
                ):
                    assert stem == q["query"] and np.array_equal(vectors, mat)
                    called.append(True)
                    return scores["key8"][i]

                result, cost = read_compact(bank, q["query"], cached)
                expected = timed[key][u]["times"] if exact else q["selections"]["key8"]
                assert [t for t, _ in result] == expected
                assert len(called) == int(not exact) and cost == 0
                for t, img in result:
                    assert img.tobytes() == rgb[slots.index(t)]
                    frames += 1
                total += 1
    assert (total, clocks, frames) == (1274, 178, 20384)
    result = {
        "at": reader.now(),
        "questions": total,
        "bypassed": clocks,
        "archived_similarity_calls": total - clocks,
        "verified_frames": frames,
    }
    write(root / "api_check.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out.resolve())
