"""Compare permutation span at fixed inversion, moved-frame and descent counts."""

import argparse
import hashlib
import itertools
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_factor import GROUPS, pilot, read, reader, write

DESIGN = "96eb2d4c1304d59f6d64205396f82ef8975b302b3fa23217ec373d0c47a23012"
ENTRY = "script/run_twin_span.py"
ARMS = ["N", "gap15", "gap19", "gap16", "gap20"]


def geometry(seq):
    if sorted(seq) != list(range(1, 7)):
        raise ValueError("invalid permutation")
    gaps = [v - u for i, u in enumerate(seq) for v in seq[:i] if v > u]
    assert 2 * sum(gaps) == sum((i - v) ** 2 for i, v in enumerate(seq, 1))
    return (
        len(gaps),
        sum(gaps),
        sum(a > b for a, b in itertools.pairwise(seq)),
        sum(i != v for i, v in enumerate(seq, 1)),
    )


def extremes():
    groups = {}
    for p in itertools.permutations(range(1, 7)):
        count, span, desc, moved = geometry(p)
        if (
            (count, desc, moved) == (7, 2, 6)
            and geometry(p[::-1])[-1] == 6
            and not {p[0], p[-1]} & {1, 6}
        ):
            groups.setdefault(span, []).append(p)
    assert {k: len(v) for k, v in groups.items()} == {15: 2, 16: 2, 19: 2}
    return groups[15], groups[19]


LOW, HIGH = extremes()


def orientation(pair):
    return hashlib.sha256(("twin-span-v1/" + pair).encode()).digest()[0] & 1


def span_orders(pair, seq):
    if len(seq) != 8 or list(seq) != sorted(set(seq)):
        raise ValueError("need eight increasing frame indices")
    i = orientation(pair)
    a, b = LOW[i], HIGH[i]
    perms = [a, b, b[::-1], a[::-1]]
    result = {"N": list(seq)}
    for name, p in zip(ARMS[1:], perms, strict=True):
        result[name] = [seq[j] for j in (0, *p, 7)]
    return result


def prior(root):
    assert reader.sha(root / "design.json") == DESIGN
    return ROOT / read(root / "design.json")["source"]


def prepare(root):
    src = prior(root)
    assert read(src / "report.json")["complete"]
    for group in GROUPS:
        d = src / group
        reader.clean.verify(d)
        out = root / group
        out.mkdir()
        (out / "frames").symlink_to((d / "frames").resolve(), target_is_directory=True)
        (out / "meta").mkdir()
        shutil.copyfile(d / "meta/data.jsonl", out / "meta/data.jsonl")
        ids = read(d / "pilot.json")
        cases = read(d / "cases.json")
        for pair in ids:
            for branch in "AB":
                u = pair + "_" + branch
                c = cases[u]
                arms = span_orders(pair, c["arms"]["N"])
                c.update(
                    arms=arms,
                    clock=dict.fromkeys(ARMS, arms["N"]),
                    untimed=ARMS,
                    archived={"N": read(d / "shards/s0" / (u + ".json"))["N"]},
                )
        write(out / "cases.json", cases)
        write(out / "pilot.json", ids)
        write(out / "coverage.json", {"references_used": False})
        pilot.freeze(
            out,
            arms=ARMS,
            protocol={
                "design_sha": DESIGN,
                "model": str(reader.MODEL_7B),
                "arms": ARMS,
                "at": reader.now(),
                "group": group,
                "source": str(d),
                "lease_mib": 21504,
            },
        )
        print(group, len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        prepare(out)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(out, list(a.gpu))
    else:
        reader.clean.verify(out)
        pilot.work(out, ARMS)
