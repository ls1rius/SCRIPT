"""Fit once, freeze, then measure W8 and endpoint W0 readouts on separate video sets."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_nlq_overlap import NLQ
from script.read_jitter import RecentKey8, read, reader, write
from script.report_reference_mask import contrast
from script_core.packet_key8 import Key8
from script_core.slot_rank import NAMES, features, fit, order
from script_core.spaced_readout import suppress

DESIGN = "08bef8acba2c5ff72c7e04c070a7da89f99b6bab492e132aed9fb5bbb3024fa4"
CUTS = (1, 4, 8, 16, 32)


def banks(base, training):
    folders = sorted(base.glob("part-*/gpu-8")) if training else [base / "gpu-8"]
    checked = read(base / "checked.json")
    assert checked["complete"]
    for out in folders:
        reader.clean.verify(out)
        assert read(out / "control/queue_status.json")["state"] == "complete"
        d = out / "shards/s0"
        for k, case in read(out / "cases.json").items():
            path = d / f"{k}.json"
            if training:
                assert reader.sha(path) == checked["hashes"][k]
            rec = read(path)
            state = d / k / "540.bin"
            assert reader.sha(state) == rec["hashes"][state.name]
            bank = RecentKey8.restore(state.read_bytes(), 8)
            uids = list(case["asks"])
            s = np.array([rec["rows"][u]["end"]["scores"] for u in uids], dtype=float)
            yield k, uids, bank.matrix(), np.array(list(bank.entries)) / 3, s


def lv_banks(src):
    base = ROOT / read(src / "design.json")["source"]
    d = base / "gpu/shards/s0"
    keep = read(src / "readouts.json")["rows"]
    for k, info in read(d / "builds.json").items():
        f = d / f"{k}.key8"
        assert reader.sha(f) == info["sha"]
        bank = Key8.restore(f.read_bytes())
        z = read(d / f"{k}.json")
        ii = [i for i, u in enumerate(z["uids"]) if u in keep]
        if ii:
            yield (
                k,
                [z["uids"][i] for i in ii],
                bank.matrix(),
                np.array(bank.times()),
                np.array(z["key8"])[ii],
            )


def training(root, base, labels):
    clips = {
        c["clip_uid"]: c
        for v in read(NLQ / "nlq_train.json")["videos"]
        for c in v["clips"]
    }
    samples = []
    primary = []
    alternate = []
    ids = set()
    for k, us, keys, ts, s in banks(base, True):
        samples.append(features(keys, s))
        for u in us:
            g = labels[u]
            assert k == g["clip"] and u not in ids
            ids.add(u)
            primary.append((ts >= g["lo"]) & (ts < g["hi"]))
            c, a, i = u.split("/")
            m = clips[c]
            q = m["annotations"][int(a)]["language_queries"][int(i)]
            assert q["query"].strip() == g["query"]
            delta = m["video_start_sec"] - g["start"]
            alternate.append(
                (ts >= q["clip_start_sec"] + delta) & (ts < q["clip_end_sec"] + delta)
            )
    x = np.concatenate(samples)
    y = np.asarray(primary)
    alt = np.asarray(alternate)
    assert (
        ids == set(labels)
        and x.shape == (1067, 192, 10)
        and y.any(axis=1).sum() == 1028
    )
    full = fit(x, y)
    change = int(np.any(y != alt, axis=1).sum())
    model = {
        "at": reader.now(),
        "names": NAMES,
        "full": full,
        "reduced": fit(x[:, :, :3], y),
        "alternate": fit(x, alt) if change else full,
        "changed_targets": change,
    }
    write(root / "model.json", model)
    return model


def select_batches(stream, model):
    chosen = {}
    for k, us, keys, ts, s in stream:
        x = features(keys, s)
        scores = {
            "raw": s,
            "full": x @ model["full"]["coef"],
            "reduced": x[:, :, :3] @ model["reduced"]["coef"],
            "alternate": x @ model["alternate"]["coef"],
        }
        rank = {a: order(v) for a, v in scores.items()}
        for i, u in enumerate(us):
            assert u not in chosen
            ranklist = {a: v[i].tolist() for a, v in rank.items()}
            nms = {
                a + "_nms": suppress(scores[a][i], list(range(192)))
                for a in ["raw", "full"]
            }
            assert all(sorted(v) == list(range(192)) for v in ranklist.values())
            chosen[u] = {"clip": k, "times": ts.tolist(), "ranks": ranklist, "nms": nms}
    return chosen


def lv_labels(base):
    labels = {}
    source = ROOT / read(base / "design.json")["source"]
    for part in source.glob("part-*"):
        labels.update(
            read(Path(read(part / "protocol.json")["old"]) / "evaluation.json")
        )
    return {
        u: {
            "video": v["video"],
            "clip": v["video"],
            "lo": v["bounds"][0],
            "hi": v["bounds"][1],
        }
        for u, v in labels.items()
        if v["bounds"]
    }


def evaluate(pred, labels):
    rows = []
    for u, r in pred.items():
        if u not in labels:
            continue
        g = labels[u]
        assert r["clip"] == g["clip"]
        pos = {i for i, t in enumerate(r["times"]) if g["lo"] <= t < g["hi"]}
        ranks = r["ranks"]
        rr = {
            a: next((i for i, j in enumerate(v, 1) if j in pos), 193)
            for a, v in ranks.items()
        }
        ok = {a: int(i <= 16) for a, i in rr.items()}
        ok.update({a: int(bool(pos.intersection(v))) for a, v in r["nms"].items()})
        different = set(ranks["full"][:16]) != set(ranks["alternate"][:16])
        rows.append(
            {
                "key": g["video"],
                "uid": u,
                "ok": ok,
                "first": rr,
                "slots": len(pos),
                "diff": different,
            }
        )
    tests = {
        a: contrast(rows, {"full": 1, a: -1})
        for a in ["raw", "reduced", "raw_nms", "full_nms"]
    }
    raw = tests["raw"]
    return {
        "n": len(rows),
        "counts": {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]},
        "by_budget": {
            a: [sum(r["first"][a] <= n for r in rows) for n in CUTS]
            for a in rows[0]["first"]
        },
        "mrr": {
            a: sum(1 / r["first"][a] for r in rows if r["slots"]) / len(rows)
            for a in rows[0]["first"]
        },
        "tests": tests,
        "clock_sensitivity": sum(r["diff"] for r in rows),
        "supported": raw["ci_pp"][0] > 0 and raw["video_sign_flip_p"] < 0.05,
        "rows": rows,
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    train, val, lv = [ROOT / spec[a] for a in ["train", "val", "lv"]]
    src = ROOT / read(val / "design.json")["input"]
    splits = read(src / "matches.json")
    assert not {g["video"] for g in splits["train"]} & {
        g["video"] for g in splits["val"]
    }
    model = training(root, train, {g["id"]: g for g in splits["train"]})
    print(model, flush=True)
    summaries = {}
    for tag, stream, n in [("nlq", banks(val, False), 444), ("lv", lv_banks(lv), 1096)]:
        selections = select_batches(stream, model)
        assert len(selections) == n
        write(root / f"{tag}_readouts.json", selections)
        labels = {g["id"]: g for g in splits["val"]} if tag == "nlq" else lv_labels(lv)
        result = evaluate(selections, labels)
        ref = read((val if tag == "nlq" else lv) / "report.json")["rows"]
        old = {
            r["uid"]: r["hits"]["W8"] if tag == "nlq" else r["ok"]["raw"] for r in ref
        }
        assert old == {r["uid"]: r["ok"]["raw"] for r in result["rows"]}
        summaries[tag] = result
        print(tag, result["counts"], result["tests"]["raw"], flush=True)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "run_qa": all(x["supported"] for x in summaries.values()),
            "cuts": CUTS,
            **summaries,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out.resolve())
