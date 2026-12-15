"""Estimate the early answer relative to the same branch's late context."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_readers import difference
from script.run_order_extension import pilot, read, reader, verify, write

ARMS = ["spread16", "first8", "last8", "gray"]
ENTRY = "script/run_late_control.py"
DESIGN = "023bd38c8465ef1ef6b9e6b608d22c2da57ac7c7e07368b55d8df2c9b93156d1"


def scoring(v):
    x, y = v["first8"], v["last8"]
    out = {
        "first8": x,
        "last8": y,
        "spread16": v["spread16"],
        "contrast": x - 0.5 * y,
        "sum": x + y,
    }
    if "gray" in v:
        out["control"] = x - 0.5 * v["gray"]
    else:
        for w in [0.25, 0.75, 1.0]:
            out["weight" + str(w)] = x - w * y
    return {k: int(np.argmax(a)) for k, a in out.items()}


def outcomes(uid, scores, q):
    gold = [ord(q["answer_" + b]) - 65 for b in "ab"]
    assert gold[0] != gold[1]
    x, y = map(scoring, scores)
    assert x.keys() == y.keys()
    return {
        "id": uid,
        "arms": {
            k: {
                "pair": [x[k], y[k]] == gold,
                "single": int(x[k] == gold[0]) + int(y[k] == gold[1]),
                "same": x[k] == y[k],
                "inverted": [x[k], y[k]] == gold[::-1],
            }
            for k in x
        },
    }


def metrics(rows):
    draws = np.random.default_rng(1213).integers(len(rows), size=(20000, len(rows)))
    counts = {
        k: {field: sum(r["arms"][k][field] for r in rows) for field in v}
        for k, v in rows[0]["arms"].items()
    }
    ok = {k: np.array([r["arms"][k]["pair"] for r in rows], int) for k in counts}
    tests = {
        k: difference(ok["contrast"] - ok[k], draws)
        for k in ["first8", "spread16", "control"]
        if k in ok
    }
    return {"n": len(rows), "counts": counts, "paired": tests}


def prepare(out, study):
    spec, _, _ = verify(study)
    assert not out.exists() and reader.sha(out.parent / "design.json") == DESIGN
    dest = out / "frames"
    dest.mkdir(parents=True)
    groups = {key: spec[key] for key in ["fresh", "pilot", "repeats"]}
    cases = {}
    ids = []
    (out / "meta").mkdir()
    shutil.copyfile(study / "fresh/meta/data.jsonl", out / "meta/data.jsonl")
    for part in ["fresh", "additional"]:
        src = study / part
        reader.clean.verify(src)
        assert read(src / "report.json")["complete"]
        ids += read(src / "pilot.json")
        for uid, c in read(src / "cases.json").items():
            v = np.load(src / "frames" / (uid + ".npy"), allow_pickle=False)
            idx = c["arms"]["spread16"]
            assert len(idx) == len(v) == 16 and idx == list(range(16))
            np.save(
                dest / (uid + ".npy"),
                np.concatenate([v, np.full_like(v[:1], 127)]),
                allow_pickle=False,
            )
            cases[uid] = {
                **{k: c[k] for k in ["question", "options", "times"]},
                "arms": {
                    "spread16": idx,
                    "first8": idx[:8],
                    "last8": idx[8:],
                    "gray": [16] * 8,
                },
                "clock": {"gray": idx[8:]},
                "archived": {
                    "spread16": read(src / "shards/s0" / (uid + ".json"))["spread16"]
                },
            }
    assert ids == groups["fresh"] + groups["pilot"] + groups["repeats"]
    write(out / "cases.json", cases)
    write(out / "pilot.json", ids)
    write(out / "coverage.json", {"intervals": "unused"})
    pilot.freeze(
        out,
        arms=ARMS,
        protocol={
            "at": reader.now(),
            "method": "late-control-7b-v1",
            "model": str(reader.MODEL_7B),
            "large": False,
            "source": str(study),
            "groups": groups,
            "arms": ARMS,
            "design_sha": DESIGN,
        },
    )


def report(out):
    reader.clean.verify(out)
    protocol = read(out / "protocol.json")
    assert reader.sha(out.parent / "design.json") == protocol["design_sha"] == DESIGN
    _, _, meta = verify(Path(protocol["source"]))
    cases = read(out / "cases.json")
    rows = {}
    for i in read(out / "pilot.json"):
        q = meta[i]
        scores = []
        for b in "AB":
            uid = i + "_" + b
            c = cases[uid]
            assert c["options"] == q["options"] and c["question"] == q["question"]
            raw = read(out / "shards/s0" / (uid + ".json"))
            assert list(raw) == ARMS
            assert raw["gray"]["tokens"] == raw["last8"]["tokens"]
            assert all(
                v["image_tokens"] == (1344 if k == "spread16" else 672)
                and len(v["raw"]) == len(q["options"])
                and np.isfinite(v["raw"]).all()
                for k, v in raw.items()
            )
            scores.append({k: np.array(v["raw"]) for k, v in raw.items()})
            np.testing.assert_allclose(
                scores[-1]["spread16"],
                c["archived"]["spread16"]["raw"],
                atol=0.05,
                rtol=0,
            )
        np.testing.assert_allclose(
            scores[0]["gray"], scores[1]["gray"], atol=0.05, rtol=0
        )
        rows[i] = outcomes(i, scores, q)
    groups = {
        k: metrics([rows[i] for i in ids]) for k, ids in protocol["groups"].items()
    }
    primary = groups["fresh"]
    assert primary["n"] == 60 and len(primary["paired"]) == 3
    success = all(
        v["net"] > 0 and v["sign_flip_p"] < 0.05 for v in primary["paired"].values()
    ) and all(
        primary["counts"]["contrast"]["single"] >= primary["counts"][k]["single"]
        for k in ["first8", "spread16"]
    )
    write(
        out / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "groups": groups,
            "supports_primary": success,
            "rows": rows,
        },
    )
    print(primary, success)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--study", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    folder = a.out.resolve()
    if a.cmd == "prepare":
        prepare(folder, a.study.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = folder / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(folder, list(a.gpu))
    elif a.cmd == "work":
        reader.clean.verify(folder)
        pilot.work(folder, ARMS)
    else:
        report(folder)
