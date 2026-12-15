"""Reference-conditional exclusion and matched-count placebo on LVBench."""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.run_capacity_curve import read, reader, work, write
from script_core.capacity_curve import rotate
from script_core.clock_query import target
from script_core.reference_mask import ARMS, PAIRS, select

ENTRY = "script/run_reference_mask.py"
DESIGN = "2dcbb6f50dd310cc82582cb61b5fafa358225f2557cde5dd676658417294907c"


def build(curve, series):
    blocks = {}
    seen = set()
    for i in range(5, 18):
        batch = f"batch-{i:03}"
        src = curve / "test" / batch
        reader.clean.verify(src)
        p = read(src / "protocol.json")
        assert (
            p["batches"] == [batch]
            and Path(p["source"]).resolve() == series
            and p["model"] == str(reader.MODEL_7B)
        )
        gold = read(src / "evaluation.json")
        sources = read(src / "sources.json")
        base = series / "qa" / batch / "shards/s0"
        for key, qs in read(src / "cases.json").items():
            assert key not in seen
            seen.add(key)
            times = bank(src / "states" / key / "compressed.bin")
            f = base / f"{key}.retrieval.json"
            assert reader.sha(f) == sources[key]["score_sha"]
            sim = read(f)
            assert sim["uids"] == list(qs)
            scores = dict(zip(sim["uids"], sim["scores"], strict=True))
            donors = rotate(key, list(qs))
            assert donors == sources[key]["rotation"]
            rows = {}
            for uid, q in qs.items():
                y = gold[uid]
                b = y["bounds"]
                if not b or not 1 <= b[1] - b[0] <= 60:
                    continue
                assert y["video"] == key
                chosen, mask = select(times, b, scores[uid], scores[donors[uid]])
                result = read(src / "shards/s0" / f"{uid}.json")
                archive = {}
                for arm, old in zip(PAIRS["base"], ("k192", "rotated")):
                    archive[arm] = result[old]
                    assert (
                        archive[arm]["times"] == chosen[arm] == q["selections"][old]
                        and archive[arm]["image_tokens"] == 1344
                    )
                checks = {
                    "mask": mask,
                    "donor": donors[uid],
                    "clock": target(q["prompt"].split("(A)")[0].strip()) is not None,
                }
                rows[uid] = {
                    "cases": {
                        "prompt": q["prompt"],
                        "selections": chosen,
                        "sizes": {k: [84] * 16 for k in ARMS},
                    },
                    "archived": archive,
                    "evaluation": y,
                    "checks": checks,
                    "prefix": base / f"{uid}.json",
                }
            if rows:
                blocks[key] = rows
    assert len(seen) == 83 and sum(map(len, blocks.values())) == 900
    return blocks


def parts(blocks, n):
    jobs = [{} for _ in range(n)]
    for k in sorted(blocks, key=lambda k: (-len(blocks[k]), k)):
        job = min(jobs, key=lambda d: sum(map(len, d.values())))
        job[k] = blocks[k]
    for job in jobs:
        data = {"cases": {}, "archived": {}, "evaluation": {}, "checks": {}}
        for key, rows in job.items():
            data["cases"][key] = {}
            for uid, row in rows.items():
                assert uid not in data["archived"]
                data["cases"][key][uid] = row["cases"]
                for name in ("evaluation", "checks", "archived"):
                    data[name][uid] = row[name]
                if "gate" not in data:
                    initial = read(row["prefix"])["top"]
                    assert initial["times"] == row["cases"]["selections"]["high16"]
                    data["gate"] = {"uid": uid, "prefix_scores": initial["raw"]}
        yield data


def prepare(curve, series, root):
    design = root / "design.json"
    assert reader.sha(design) == DESIGN
    blocks = build(curve, series)
    for i, obj in enumerate(parts(blocks, read(design)["parts"])):
        out = root / f"part-{i}"
        out.mkdir()
        (out / "states").symlink_to(series / "states", target_is_directory=True)
        for name, x in obj.items():
            write(out / (name + ".json"), x)
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": str(reader.MODEL_7B),
                "questions": len(obj["evaluation"]),
                "videos": list(obj["cases"]),
                "design_sha": DESIGN,
                "curve": str(curve),
                "series": str(series),
            },
        )
        shutil.copyfile(design, out / "design.json")
        for d in ["script", "script_core"]:
            for file in (ROOT / d).rglob("*.py"):
                dest = out / "runtime" / file.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)
        files = (
            list(out.glob("*.json"))
            + list((out / "runtime").rglob("*.py"))
            + [out / "states" / k / "compressed.bin" for k in obj["cases"]]
        )
        write(
            out / "frozen_hashes.json",
            {str(f.relative_to(out)): reader.sha(f) for f in files},
        )
        print(out, len(obj["cases"]), len(obj["evaluation"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    for k in ["out", "curve", "series"]:
        p.add_argument("--" + k, type=Path, required=k == "out")
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.curve.resolve(), a.series.resolve(), root)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    else:
        reader.clean.verify(root)
        work(root, multires=True)
