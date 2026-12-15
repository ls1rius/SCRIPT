"""LVBench development factorial: write capacity, matched list and readout order."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_readers import sign_flip
from script.report_long_memory import compare
from script.run_lv_order import bank, read, reader, work, write
from script_core.order_cross import presentations, score, video_interval

DESIGN = "652a62d0bb0a29255ae654047f7b21d01bee0782c6a36afc4164bc9a38160fe0"
ENTRY = "script/run_order_cross.py"


def build(src):
    reader.clean.verify(src)
    orig = read(src / "cases.json")
    sources = read(src / "sources.json")
    labels = read(src / "evaluation.json")
    records = read(src / "report.json")
    assert records["complete"] and len(orig) == 20 and len(labels) == 275
    archive = read(src / "archived.json")
    inputs = {}
    reference = {}
    for key, qs in orig.items():
        file = Path(sources[key]["retrieval"])
        assert reader.sha(file) == sources[key]["sha"]
        sim = read(file)
        path = src / "states" / key / "compressed.bin"
        n = int.from_bytes(path.read_bytes()[:4], "little")
        selected = {uid: q["selections"]["natural"] for uid, q in qs.items()}
        plans = presentations(key, n, bank(path), sim, selected)
        inputs[key] = {}
        for uid, q in qs.items():
            assert labels[uid]["video"] == key
            inputs[key][uid] = {"prompt": q["prompt"], **plans[uid]}
            ref = read(src / "shards/s0" / (uid + ".json"))
            for k in ["natural", "middle_rev"]:
                assert (
                    ref[k]["untimed"]
                    and ref[k]["presentation"] == q["presentation"][k]
                    and ref[k]["image_tokens"] == 1344
                )
            reference[uid] = {k: ref[k] for k in ["natural", "middle_rev"]}
    return {
        "cases": inputs,
        "evaluation": labels,
        "archived": archive,
        "gate": read(src / "gate.json"),
        "reference": reference,
    }


def prepare(src, out):
    assert not out.exists() and reader.sha(out.parent / "design.json") == DESIGN
    obj = build(src)
    out.mkdir()
    (out / "states").symlink_to(src / "states", target_is_directory=True)
    for name, val in obj.items():
        write(out / (name + ".json"), val)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "model": str(reader.MODEL_7B),
            "questions": 275,
            "videos": list(obj["cases"]),
            "source": str(src),
            "design_sha": DESIGN,
        },
    )
    shutil.copyfile(out.parent / "design.json", out / "design.json")
    for d in ["script", "script_core"]:
        for f in (ROOT / d).rglob("*.py"):
            dest = out / "runtime" / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    files = (
        list(out.glob("*.json"))
        + list((out / "runtime").rglob("*.py"))
        + [out / "states" / k / "compressed.bin" for k in obj["cases"]]
    )
    write(
        out / "frozen_hashes.json",
        {str(f.relative_to(out)): reader.sha(f) for f in files},
    )


def interact(rows, ctrl, metric):
    def get(r, k):
        return int(r["ok"][k]) if metric == "accuracy" else r["scores"][k][metric]

    delta = [
        get(r, "natural") - get(r, "middle_rev") - get(r, ctrl) + get(r, ctrl + "_rev")
        for r in rows
    ]
    stat = video_interval([r["key"] for r in rows], delta)
    if metric == "accuracy":
        stat["sign_flip_p"] = sign_flip(
            np.array(list(stat["per_video_sum"].values()), int)
        )
    return stat


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    obj = build(Path(read(out / "protocol.json")["source"]))
    for name, x in obj.items():
        assert read(out / (name + ".json")) == x
    rows = []
    for key, qs in obj["cases"].items():
        for uid, q in qs.items():
            res = read(out / "shards/s0" / (uid + ".json"))
            ref = obj["reference"][uid]
            assert list(res) == list(q["selections"])
            gold = obj["evaluation"][uid]["answer"]
            np.testing.assert_allclose(
                res["high16"]["raw"],
                obj["archived"][uid]["high16"]["raw"],
                rtol=0,
                atol=0.05,
            )
            for k, v in res.items():
                assert v["image_tokens"] == 1344 and v["times"] == q["selections"][k]
                if k != "high16":
                    assert (
                        v["untimed"]
                        and v["presentation"] == q["presentation"][k]
                        and v["tokens"] == ref["natural"]["tokens"]
                    )
            scores = {k: score(v["raw"], gold) for k, v in {**ref, **res}.items()}
            ok = {k: v["pred"] == gold for k, v in scores.items()}
            overlap = {
                k: len(set(q["selections"][k]) & set(q["selections"]["high16"]))
                for k in ["rotated", "small"]
            }
            rows.append(
                {"uid": uid, "key": key, "scores": scores, "ok": ok, "overlap": overlap}
            )
    assert len(rows) == len({r["uid"] for r in rows}) == 275
    correct = {k: sum(r["ok"][k] for r in rows) for k in rows[0]["ok"]}
    assert [correct[k] for k in ["high16", "natural", "middle_rev"]] == [117, 127, 112]
    interaction = {
        k: {m: interact(rows, k, m) for m in ["accuracy", "centered", "logp"]}
        for k in ["rotated", "small"]
    }
    comparisons = []
    for a, b in [
        ("natural", "rotated"),
        ("natural", "small"),
        ("natural", "middle_rev"),
        ("rotated", "rotated_rev"),
        ("small", "small_rev"),
        ("middle_rev", "rotated_rev"),
        ("middle_rev", "small_rev"),
    ]:
        c = compare(a, b, rows)
        c["changes"] = sum(
            r["scores"][a]["pred"] != r["scores"][b]["pred"] for r in rows
        )
        comparisons.append(c)
    result = {
        "at": reader.now(),
        "complete": True,
        "correct": correct,
        "comparisons": comparisons,
        "interaction": interaction,
        "supports_interaction": interaction["rotated"]["accuracy"]["ci"][0] > 0,
        "supports_capacity_transfer": all(
            c["video_bootstrap_95pp"][0] > 0 for c in comparisons[:2]
        ),
        "overlap": {
            k: float(np.mean([r["overlap"][k] for r in rows]))
            for k in ["rotated", "small"]
        },
        "rows": rows,
    }
    write(out / "report.json", result)
    print(correct, interaction["rotated"]["accuracy"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", required=True, type=Path)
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
        work(root, order_mode=True)
    else:
        report(root)
