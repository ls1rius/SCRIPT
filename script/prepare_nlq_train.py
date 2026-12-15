"""Prepare W8 training streams with no validation video, query or file overlap."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.measure_recent_bytes import measure
from script.run_nlq_transfer import (
    CAPS,
    PHASE,
    POLICY,
    capture,
    freeze,
    read,
    reader,
    write,
)

DESIGN = "34672abe58241fd126800cfae9d0bf94fed808d4fcd3387cb561b8401886be64"


def train_cases(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    split = read(src / "matches.json")
    sha = read(src / "aliases.json")["sha256"]
    for field in ["clip", "id", "video"]:
        assert not {r[field] for r in split["train"]} & {r[field] for r in split["val"]}
    assert not {sha[r["clip"]] for r in split["train"]} & {
        sha[r["clip"]] for r in split["val"]
    }
    cases = {}
    for r in split["train"]:
        asks = cases.setdefault(r["clip"], {"n": 540, "asks": {}})["asks"]
        asks[r["id"]] = {"start": 540, "stem": r["query"]}
    assert len(cases) == 261 and sum(len(v["asks"]) for v in cases.values()) == 1067
    assert len({r["video"] for r in split["train"]}) == 179
    return cases, sha, spec


def one(job):
    root, k, digest = job
    row = capture(job)
    assert row["source"] == digest
    measure((root, root / "sizes", k))
    return row


def prepare(root, j):
    cases, sha, spec = train_cases(root)
    part = root / f"part-{j}"
    part.mkdir()
    (part / "sizes").mkdir()
    subset = {k: cases[k] for k in sorted(cases)[j::3]}
    assert len(subset) == 87
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for v in pool.map(one, [(part, k, sha[k]) for k in subset]):
            rows.append(v)
            write(
                part / "progress.json",
                {"at": reader.now(), "done": len(rows), "n": len(subset)},
            )
    write(part / "captures.json", rows)
    (part / "design.json").write_bytes((root / "design.json").read_bytes())
    out = part / "gpu-8"
    (out / "tapes").mkdir(parents=True)
    for k in subset:
        (out / "tapes" / k).symlink_to(part / (k + ".tape"))
    write(out / "cases.json", subset)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "clip": spec["clip"],
            "reserve": 8,
            "cap": CAPS[8],
            "policy": POLICY[8],
            "rate": 3,
            "phases": dict(PHASE),
        },
    )
    freeze(out, design=DESIGN)
    frozen = ROOT / spec["val"] / "gpu-8/runtime"
    for f in [
        "script/run_nlq_transfer.py",
        "script/run_recent_defer.py",
        "script_core/recent_defer.py",
        "script_core/recent_key8.py",
        "script_core/packet_key8.py",
    ]:
        assert reader.sha(frozen / f) == reader.sha(out / "runtime" / f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", type=int, choices=[0, 1, 2], required=True)
    a = p.parse_args()
    prepare(a.out.resolve(), a.part)
