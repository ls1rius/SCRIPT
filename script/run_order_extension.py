"""Confirm a clock-free fixed-endpoint order effect without evidence annotations."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_readers import difference
from script.fetch_order_extension import plan
from script.run_history_reader import pilot, read, reader, write
from script_core.early_memory import advance
from script_core.order_extension import ARMS, indices

DESIGN = "58b45efe788143dc1776fe66e772aedb99b75fba187528f43f05fddab4291be7"
ENTRY = "script/run_order_extension.py"


def verify(study):
    spec = read(study / "cohort.json")
    base, local, other = map(Path, spec["paths"])
    assert local.parent == other.parent
    frozen, rows = plan(study, base, local.parent)
    assert frozen == spec and spec["design_sha"] == DESIGN
    return spec, base, {r["pair_id"]: r for r in rows}


def prepare(study, out, group):
    if out.exists():
        raise ValueError(out)
    spec, base, meta = verify(study)
    ids = spec["fresh"] if group == "fresh" else spec["pilot"] + spec["repeats"]
    src = study / "decoded"
    choices = {}
    for pair in ids:
        q = meta[pair]
        for branch in "AB":
            uid = pair + "_" + branch
            c = read(src / (uid + ".json"))
            assert (
                reader.sha(src / (uid + ".npy")) == c["sha"]
                and c["times"][-1] < q["t_query"]
            )
            c.update(question=q["question"], options=q["options"])
            if pair in spec["pilot"]:
                saved = read(base / "shards/s0" / f"{uid}.json")
                c.update(archived={"spread16": saved["spread16"]})
            choices[uid] = c
    out.mkdir(parents=True)
    (out / "frames").symlink_to(src, target_is_directory=True)
    (out / "meta").mkdir()
    shutil.copyfile(base / "meta/data.jsonl", out / "meta/data.jsonl")
    write(out / "pilot.json", ids)
    write(out / "cases.json", choices)
    write(out / "coverage.json", {"status": "unused_without_reference_intervals"})
    protocol = {
        "method": "twinpast-order-fresh-v1",
        "at": reader.now(),
        "source": str(study),
        "group": group,
        "large": False,
        "model": str(reader.MODEL_7B),
        "arms": ARMS,
        "pairs": len(ids),
        "design_sha": DESIGN,
        "cohort_sha": reader.sha(study / "cohort.json"),
    }
    pilot.freeze(out, arms=ARMS, protocol=protocol)


def collect(out):
    reader.clean.verify(out)
    protocol = read(out / "protocol.json")
    study = Path(protocol["source"])
    spec, base, meta = verify(study)
    assert reader.sha(study / "cohort.json") == protocol["cohort_sha"]
    cases = read(out / "cases.json")
    result = []
    greedy = []
    trace = {}
    for n in range(1, max(v["observations"] for v in cases.values()) + 1):
        greedy = advance(greedy, n)
        if n >= 16:
            trace[n] = indices(n, greedy)
    for pair in read(out / "pilot.json"):
        answers = {}
        for branch in "AB":
            uid = pair + "_" + branch
            c = cases[uid]
            q = meta[pair]
            rows = read(out / "shards/s0" / f"{uid}.json")
            assert (
                list(rows) == ARMS
                and c["question"] == q["question"]
                and c["options"] == q["options"]
            )
            assert c["times"][-1] < q["t_query"] and c["untimed"] == [
                "plain",
                "plain_middle_rev",
            ]
            assert rows["plain"]["tokens"] == rows["plain_middle_rev"]["tokens"]
            if pair in spec["pilot"]:
                saved = read(base / "shards/s0" / f"{uid}.json")["spread16"]
                np.testing.assert_allclose(
                    rows["spread16"]["raw"], saved["raw"], rtol=0, atol=0.05
                )
                assert np.argmax(saved["raw"]) == np.argmax(rows["spread16"]["raw"])
            for k, r in rows.items():
                idx = c["arms"][k]
                assert [c["ordinals"][j] for j in idx] == trace[c["observations"]][k]
                assert c["clock"][k] == sorted(idx)
                assert (
                    r["image_tokens"] == 84 * len(idx)
                    and len(r["raw"]) == len(q["options"])
                    and np.isfinite(r["raw"]).all()
                )
            answers[branch] = {
                k: "ABCDEF"[np.argmax(r["raw"])] for k, r in rows.items()
            }
        ok = {
            k: all(answers[b][k] == q["answer_" + b.lower()] for b in "AB")
            for k in ARMS
        }
        result.append({"id": pair, "task": q["task"], "pred": answers, "ok": ok})
    assert len(result) == protocol["pairs"]
    return result


def summary(rows):
    draws = np.random.default_rng(1213).integers(len(rows), size=(20000, len(rows)))
    scores = {k: np.array([int(r["ok"][k]) for r in rows]) for k in ARMS}
    return {
        "n": len(rows),
        "correct": {k: int(v.sum()) for k, v in scores.items()},
        "interior": difference(scores["plain"] - scores["plain_middle_rev"], draws),
        "full": difference(scores["spread16"] - scores["reverse"], draws),
        "greedy": difference(scores["demand8"] - scores["spread8"], draws),
        "more_slots": difference(scores["spread16"] - scores["spread8"], draws),
    }


def report(out):
    rows = collect(out)
    stats = summary(rows)
    x = stats["interior"]
    primary = read(out / "protocol.json")["group"] == "fresh"
    supported = (x["net"] > 0 and x["sign_flip_p"] < 0.05) if primary else None
    data = {
        "at": reader.now(),
        "complete": True,
        "all": stats,
        "supports_primary": supported,
        "rows": rows,
    }
    write(out / "report.json", data)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--group", choices=["fresh", "additional"])
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        if not a.group:
            p.error("select a group")
        prepare(out.parent, out, a.group)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(out, list(a.gpu))
    elif a.cmd == "work":
        reader.clean.verify(out)
        pilot.work(out, ARMS)
    else:
        report(out)
