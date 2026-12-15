"""Pair the same replacements under exact-vs-adjacent deletion. See frozen design."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.report_long_memory import compare
from script.run_capacity_curve import read, reader, work, write
from script_core.surround import adjusted, clock, surround

ENTRY = "script/run_surround.py"
DESIGN = "61f6ed9a0b0bf0bde9582e581a8de3febcc59544b9e72903a20ed5bc6e82d32c"


def build(src):
    reader.clean.verify(src)
    assert read(src / "report.json")["complete"]
    sources = read(src / "sources.json")
    labels = read(src / "evaluation.json")
    data = read(src / "cases.json")
    archive = {}
    for key, qs in data.items():
        times = bank(src / "states" / key / "compressed.bin")
        orig = Path(sources[key]["readout"])
        prompts = read(orig / "queries.json")[key]
        for uid, q in qs.items():
            chosen, h = surround(times, labels[uid]["bounds"])
            old = read(orig / "shards/s0" / f"{uid}.json")
            assert q["prompt"] == prompts[uid]["prompt"] and labels[uid]["video"] == key
            archive[uid] = {
                "k16": old["compressed"],
                "top": old["top"],
                "near": old["ref16"],
            }
            chosen = {
                "k16": q["selections"]["k16"],
                "top": q["selections"]["k192"],
                **chosen,
            }
            for k, v in archive[uid].items():
                assert chosen[k] == v["times"] and v["image_tokens"] == 1344
            qs[uid] = {"prompt": q["prompt"], "selections": chosen, "h": h}
    assert (
        len(archive) == 181
        and sum(q["h"] > 0 for qs in data.values() for q in qs.values()) == 99
    )
    return data, archive


def prepare(src, out):
    if out.exists() or reader.sha(out.parent / "design.json") != DESIGN:
        raise ValueError("bad root")
    data, archive = build(src)
    out.mkdir(parents=True)
    (out / "states").symlink_to(src / "states", target_is_directory=True)
    write(out / "cases.json", data)
    write(out / "archived.json", archive)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "source": str(src),
            "model": str(reader.MODEL_7B),
            "questions": 181,
            "videos": list(data),
            "design_sha": DESIGN,
        },
    )
    for f in ["evaluation.json", "gate.json"]:
        shutil.copyfile(src / f, out / f)
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    for d in ["script", "script_core"]:
        for file in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / file.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
    files = (
        list(out.glob("*.json"))
        + list((out / "runtime").rglob("*.py"))
        + [out / "states" / k / "compressed.bin" for k in data]
    )
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    spec = read(out / "design.json")
    data, archive = build(Path(read(out / "protocol.json")["source"]))
    assert data == read(out / "cases.json") and archive == read(out / "archived.json")
    gold = read(out / "evaluation.json")
    rows = []
    for key, qs in data.items():
        for uid, q in qs.items():
            v = read(out / "shards/s0" / f"{uid}.json")
            assert set(v) == set(q["selections"])
            p = {}
            for k, r in v.items():
                assert r["times"] == q["selections"][k] and r["image_tokens"] == 1344
                assert r.get("displayed_times", r["times"]) == clock(q, k)
                if k in archive[uid]:
                    np.testing.assert_allclose(
                        r["raw"], archive[uid][k]["raw"], atol=0.05, rtol=0
                    )
                    assert np.argmax(r["raw"]) == np.argmax(archive[uid][k]["raw"])
                assert np.isfinite(r["raw"]).all() and len(r["raw"]) == 4
                p[k] = "ABCD"[np.argmax(r["raw"])]
            assert v["context"]["tokens"] == v["far"]["tokens"]
            if not q["h"]:
                assert v["context"]["raw"] == v["near"]["raw"] == v["matched"]["raw"]
            rows.append(
                {
                    "key": key,
                    "uid": uid,
                    "h": q["h"],
                    "pred": p,
                    "ok": {k: x == gold[uid]["answer"] for k, x in p.items()},
                }
            )
    stored = [r for r in rows if r["h"]]
    assert len(rows) == 181 and len(stored) == 99

    def summary(z):
        return {
            "n": len(z),
            "correct": {k: sum(r["ok"][k] for r in z) for k in z[0]["ok"]},
            "effects": [
                compare(a, b, z) for a, b in spec["primary"] + spec["secondary"]
            ],
        }

    primary = []
    for (a, b), z in zip(spec["primary"], [rows, stored]):
        c = compare(a, b, z)
        ci = adjusted(z, a, b)
        c.update(adjusted_975pp=ci, supported=c["net"] > 0 and ci[0] > 0)
        primary.append(c)
    result = {
        "at": reader.now(),
        "complete": True,
        "primary": primary,
        "all": summary(rows),
        "stored": summary(stored),
        "absent": summary([r for r in rows if not r["h"]]),
        "rows": rows,
    }
    write(out / "report.json", result)
    print(primary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(a.source.resolve(), root)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        reader.clean.verify(root)
        work(root, display_clock=clock)
    else:
        report(root)
