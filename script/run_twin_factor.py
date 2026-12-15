"""Block order interventions on the same eight stored images per branch."""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_order_extension import pilot, read, reader, verify, write

DESIGN = "524b33f507541157d1645752c419062b54ec44d8366909ff6972dac5ea02ac4b"
GROUPS = ("dev", "replica", "fresh", "additional")
ANCHORS = {"N": "plain", "B": "plain_middle_rev"}
ARMS = ["N", "B", "F2", "R2", "F3", "R3"]


def orders(seq):
    if len(seq) != 8 or len(set(seq)) != 8:
        raise ValueError("expected eight distinct frames")
    a = list(seq)
    res = {"N": a, "B": a[:1] + a[-2:0:-1] + a[-1:]}
    for w in (2, 3):
        blocks = [a[i : i + w] for i in range(1, 7, w)]
        res[f"F{w}"] = a[:1] + [item for b in blocks for item in b[::-1]] + a[-1:]
        res[f"R{w}"] = a[:1] + [item for b in blocks[::-1] for item in b] + a[-1:]
    return res


def source(root, group):
    assert reader.sha(root / "design.json") == DESIGN
    design = read(root / "design.json")
    study = ROOT / design["study"]
    src = (ROOT / design["untimed"] if group in GROUPS[:2] else study) / group
    reader.clean.verify(src)
    spec, _, meta = verify(study)
    ids = spec[group] if group != "additional" else spec["pilot"] + spec["repeats"]
    assert ids == read(src / "pilot.json") and read(src / "report.json")["complete"]
    return src, ids, meta


def prepare(root, group):
    src, ids, meta = source(root, group)
    original = read(src / "cases.json")
    cases = {}
    for pair in ids:
        for branch in "AB":
            u = pair + "_" + branch
            c = original[u]
            arms = orders(c["arms"]["plain"])
            assert (
                sorted(arms["N"]) == arms["N"]
                and arms["B"] == c["arms"]["plain_middle_rev"]
            )
            assert set(c["untimed"]) == set(ANCHORS.values())
            assert c["times"][-1] < meta[pair]["t_query"]
            assert all(c[k] == meta[pair][k] for k in ("question", "options"))
            saved = read(src / "shards/s0" / (u + ".json"))
            cases[u] = {
                **{k: c[k] for k in ("question", "options", "times", "id")},
                "arms": arms,
                "clock": dict.fromkeys(ARMS, arms["N"]),
                "untimed": ARMS,
                "archived": {k: saved[a] for k, a in ANCHORS.items()},
            }
    out = root / group
    out.mkdir()
    (out / "frames").symlink_to((src / "frames").resolve(), target_is_directory=True)
    (out / "meta").mkdir()
    shutil.copyfile(src / "meta/data.jsonl", out / "meta/data.jsonl")
    write(out / "pilot.json", ids)
    write(out / "cases.json", cases)
    write(out / "coverage.json", {"references_used": False})
    pilot.freeze(
        out,
        arms=ARMS,
        protocol={
            "at": reader.now(),
            "source": str(src),
            "design_sha": DESIGN,
            "arms": ARMS,
            "group": group,
            "model": str(reader.MODEL_7B),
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
        for group in GROUPS:
            prepare(out, group)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = out / "runtime"
        reader.ENTRY = "script/run_twin_factor.py"
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(out, list(a.gpu))
    else:
        reader.clean.verify(out)
        pilot.work(out, ARMS)
