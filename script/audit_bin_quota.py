"""Freeze the entire quota sweep before scoring actual interval coverage."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_suffix_coverage import banks, read, reader, write
from script_core.bin_quota import adaptive, sweep
from script_core.mixed_read import mixed

DESIGN = "5079edd1dae1f3c803219e5409ec9b8108383ff69eaf5970be9d8c0343c0ebb4"


def choose(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["banks"]
    assert reader.sha(src / "choices.json") == spec["sha"]
    rows = read(src / "choices.json")["rows"]
    dest = root / "choices.jsonl"
    with dest.open("x") as f:
        n = 0
        for old, (r, t, z, prior) in zip(
            rows, banks(read(src / "design.json")), strict=True
        ):
            assert all(old[k] == v for k, v in r.items())
            if r["w"] != 32:
                continue
            times = t.tolist()
            assert times[-32] // 1000 == r["stop"] - 32
            scores = z.tolist()
            curves = sweep(scores)
            main = adaptive(scores)
            q = sum(i >= 160 for i in main)
            matched = curves["top"][q]
            assert main == curves["adaptive"][4]
            assert [i for i in main if i < 160] == [i for i in matched if i < 160]
            assert [times[i] for i in curves["adaptive"][0]] == old["ticks"]["global"]
            methods = {
                "global": curves["adaptive"][0],
                "adaptive": main,
                "matched": matched,
                "midfill": adaptive(scores, 4, True),
                "mixed": mixed(list(range(192)), scores),
            }
            for m in ("suffix", "anchor"):
                methods[m] = [times.index(x) for x in old["ticks"][m]]
            for ids in [*methods.values(), *(c for vs in curves.values() for c in vs)]:
                assert (
                    sorted(set(ids)) == ids
                    and len(ids) == 16
                    and 0 <= ids[0]
                    and ids[-1] < 192
                )
            data = {
                **r,
                "times": times,
                "scores": scores,
                "curves": curves,
                "methods": methods,
            }
            f.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
            n += 1
    assert n == 1557
    write(
        root / "selection.json", {"n": n, "sha": reader.sha(dest), "at": reader.now()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    choose(p.parse_args().out.resolve())
