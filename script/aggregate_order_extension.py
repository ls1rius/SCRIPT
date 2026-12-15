"""Join pair outcomes without treating repeated question stems as new primary evidence."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import functools
import operator

from script.audit_order_readers import sign_flip
from script.fetch_order_extension import normalized
from script.run_order_extension import (
    ARMS,
    collect,
    read,
    reader,
    summary,
    verify,
    write,
)


def prior(group, roots, spec, meta):
    order, untimed, early = [p / group for p in roots]
    for d in [order, untimed, early]:
        assert (
            read(d / "report.json")["complete"]
            and read(d / "pilot.json") == spec[group]
        )
        assert reader.sha(d / "meta/data.jsonl") == spec["source_sha"]
    sources = [order, order, untimed, untimed, early, early]
    cases = {d: read(d / "cases.json") for d in set(sources)}
    frozen = {d: read(d / "frozen_hashes.json") for d in set(sources)}
    records = []
    for pair in spec[group]:
        q = meta[pair]
        p = {}
        for b in "AB":
            uid = pair + "_" + b
            assert len({frozen[d][f"frames/{uid}.npy"] for d in cases}) == 1
            raw = {d: read(d / "shards/s0" / f"{uid}.json") for d in cases}
            for d, c in cases.items():
                assert (
                    c[uid]["options"] == q["options"]
                    and c[uid]["question"] == q["question"]
                )
                assert c[uid]["times"] == cases[order][uid]["times"]
                np.testing.assert_allclose(
                    raw[order]["spread16"]["raw"],
                    raw[d]["spread16"]["raw"],
                    atol=0.05,
                    rtol=0,
                )
            p[b] = {}
            for k, d in zip(ARMS, sources):
                v = raw[d][k]
                assert v["image_tokens"] == (
                    1344 if k in ["reverse", "spread16"] else 672
                )
                assert (k in cases[d][uid].get("untimed", [])) == k.startswith("plain")
                p[b][k] = "ABCDEF"[np.argmax(v["raw"])]
        ok = {k: all(p[b][k] == q["answer_" + b.lower()] for b in "AB") for k in ARMS}
        records.append({"id": pair, "task": q["task"], "pred": p, "ok": ok})
    return records


def cluster(rows, meta, a, b):
    counts = {}
    for r in rows:
        stem = normalized(meta[r["id"]])
        x = counts.setdefault(stem, [0, 0])
        x[0] += int(r["ok"][a]) - int(r["ok"][b])
        x[1] += 1
    d = np.array(list(counts.values()), dtype=int)
    rng = np.random.default_rng(1213)
    delta = []
    for _ in range(20):
        total = d[rng.integers(len(d), size=(1000, len(d)))].sum(axis=1)
        delta.extend(100 * total[:, 0] / total[:, 1])
    return {
        "stems": len(d),
        "sign_flip_p": sign_flip(d[:, 0]),
        "ci": np.quantile(delta, [0.025, 0.975]).tolist(),
    }


def run(study, untimed, early):
    spec, _, meta = verify(study)
    split = {}
    for name in ["fresh", "additional"]:
        out = study / name
        rows = collect(out)
        assert rows == read(out / "report.json")["rows"]
        for part in ["fresh"] if name == "fresh" else ["pilot", "repeats"]:
            split[part] = [r for r in rows if r["id"] in spec[part]]
    for group in ["dev", "replica"]:
        split[group] = prior(
            group, [Path(spec["paths"][1]).parent, untimed, early], spec, meta
        )
    for k, v in split.items():
        assert [r["id"] for r in v] == spec[k]
    rows = functools.reduce(operator.iadd, split.values(), [])
    assert len(rows) == len({r["id"] for r in rows}) == len(meta) == 350
    tasks = {
        task: summary([r for r in rows if r["task"] == task])
        for task in sorted({r["task"] for r in rows})
    }
    result = {
        "at": reader.now(),
        "all": summary(rows),
        "by_group": {k: summary(v) for k, v in split.items()},
        "by_task": tasks,
        "rows": rows,
        "cluster": {
            k: cluster(rows, meta, a, b)
            for k, a, b in [
                ("interior", "plain", "plain_middle_rev"),
                ("full", "spread16", "reverse"),
                ("greedy", "demand8", "spread8"),
                ("more_slots", "spread16", "spread8"),
            ]
        },
    }
    write(study / "aggregate.json", result)
    print(result["all"], result["cluster"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["study", "untimed", "early"]:
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    run(a.study, a.untimed, a.early)
