"""Matched query-time controls for ranking two images in the pure luma archive."""

from pathlib import Path
import argparse, sys, itertools, hashlib
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_qa import (
    inputs as base,
    freeze,
    pilot,
    LEASE,
    YUV,
    reader,
    read,
    write,
    select,
    HEAD,
    INFO,
    start,
    SIZE,
)
from script.run_twin_focus import plan
from script.run_twin_luma import Signal
from script.report_twin_repeat import credit, contrast
from script.report_twin_ledger import normalized

ENTRY = "script/run_twin_luma_rank.py"
DESIGN = "be988264de69cf9e8811bf764853cde79e3679f1c98c3875f944d9751c86cf6e"
ARMS = list("LUR")


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    old = ROOT / cfg["baseline"]
    assert reader.sha(old / "report.json") == cfg["sha"]
    assert reader.sha(old / "7b/frozen_hashes.json") == cfg["frozen"]
    assert read(old / "7b/control/queue_status.json")["state"] == "complete"
    reader.clean.verify(old / "7b")
    src, _, meta = base(old)
    return src, old / "7b", meta


def prepare(root):
    src, old, meta = inputs(root)
    prev = read(old / "cases.json")
    data = read(src / "records.json")
    cv2.setNumThreads(1)
    d = root / "7b"
    (d / "frames").mkdir(parents=True)
    cases = {}
    count = 0
    for uid, q in meta.items():
        for b in "AB":
            k = uid + "_" + b
            path = src / "states" / (k + "_LL")
            assert reader.sha(path) == data[k]["arms"]["LL"]["sha"]
            headers, top = select(path, "LL")
            choices = dict(L=top, U=plan(uid, headers, "U"), R=plan(uid, headers, "R"))
            images = {}
            picks = {}
            for a, indices in choices.items():
                picks[a] = []
                with path.open("rb") as f:
                    for j in indices:
                        i, t, _, _ = headers[j]
                        f.seek(start(j) + INFO.size)
                        rgb = cv2.cvtColor(
                            np.frombuffer(f.read(YUV), np.uint8).reshape(294, 336),
                            cv2.COLOR_YUV2RGB_I420,
                        )
                        images[i] = (t, rgb)
                        picks[a].append(i)
            ids = sorted(images)
            arms = {a: [ids.index(i) for i in v] for a, v in picks.items()}
            frames = np.stack([images[i][1] for i in ids])
            c = prev[k]
            assert (
                c["question"] == q["question"]
                and c["options"] == q["options"]
                and "LL" in c["untimed"]
            )
            assert np.array_equal(
                frames[arms["L"]],
                np.load(old / "frames" / (k + ".npy"))[c["arms"]["LL"]],
            )
            archived = read(old / "shards/s0" / (k + ".json"))["LL"]
            count += len(set(map(tuple, arms.values()))) - int(bool(cases))
            cases[k] = dict(
                ordinals=ids,
                times=[images[i][0] for i in ids],
                arms=arms,
                untimed=ARMS,
                options=q["options"],
                question=q["question"],
                archived={a: archived for a, v in arms.items() if v == arms["L"]},
            )
            np.save(d / "frames" / (k + ".npy"), frames, allow_pickle=False)
    assert len(cases) == 284
    write(d / "cases.json", cases)
    write(
        d / "protocol.json",
        dict(
            at=reader.now(),
            model=str(reader.MODEL_7B),
            lease=LEASE,
            branches=len(cases),
            bytes=SIZE,
            read_bytes=HEAD.size + 8 * INFO.size + 2 * YUV,
            new=count,
        ),
    )
    freeze(d, design=DESIGN)
    print(count)


def audit(root):
    src, old, meta = inputs(root)
    d = root / "7b"
    reader.clean.verify(d)
    cv2.setNumThreads(1)
    cases = read(d / "cases.json")
    groups = {}
    for uid, q in meta.items():
        r = groups.setdefault(q["task"], {a: dict(same=0, hit=0) for a in ARMS})
        h = (
            int.from_bytes(hashlib.sha256(("focus-v1/" + uid).encode()).digest(), "big")
            % 28
        )
        for b in "AB":
            k = uid + "_" + b
            c = cases[k]
            records = Signal.restore((src / "states" / (k + "_LL")).read_bytes()).read()
            top = sorted(
                np.argsort([-(v[0][3] >> 32) for v in records], kind="stable")[
                    :2
                ].tolist()
            )
            frames = np.load(d / "frames" / (k + ".npy"))
            assert (
                c["question"] == q["question"]
                and c["options"] == q["options"]
                and c["untimed"] == ARMS
            )
            for a, seq in zip(
                ARMS, [top, [1, 5], list(itertools.combinations(range(8), 2))[h]]
            ):
                ts = []
                for j, o in zip(c["arms"][a], seq, strict=True):
                    raw, buf = records[o]
                    assert (
                        raw[:2] == (c["ordinals"][j], c["times"][j])
                        and raw[1] < q["t_query"]
                    )
                    assert np.array_equal(
                        frames[j],
                        cv2.cvtColor(
                            np.frombuffer(buf, np.uint8).reshape(294, 336),
                            cv2.COLOR_YUV2RGB_I420,
                        ),
                    )
                    ts.append(raw[1])
                r[a]["same"] += int(seq == top)
                if q["evidence_intervals"]:
                    r[a]["hit"] += int(
                        all(
                            any(lo <= t <= hi for t in ts)
                            for lo, hi in q["evidence_intervals"][b]
                        )
                    )
    write(root / "audit.json", dict(design=DESIGN, groups=groups))
    print(groups)


def report(root):
    src, old, meta = inputs(root)
    d = root / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    cases = read(d / "cases.json")
    rows = []
    costs = []
    for uid, q in meta.items():
        scores = []
        for b in "AB":
            k = uid + "_" + b
            out = read(d / "shards/s0" / (k + ".json"))
            assert list(out) == ARMS and len({v["tokens"] for v in out.values()}) == 1
            assert (
                out["L"]["raw"] == read(old / "shards/s0" / (k + ".json"))["LL"]["raw"]
            )
            same = {}
            side = {}
            for a, v in out.items():
                assert v["image_tokens"] == 168 and len(v["raw"]) == len(q["options"])
                assert same.setdefault(tuple(cases[k]["arms"][a]), v["raw"]) == v["raw"]
                side[a] = credit(v["raw"], ord(q["answer_" + b.lower()]) - 65)
                if v["seconds"] is not None:
                    costs.append(v["seconds"])
            scores.append(side)
        x, y = scores
        rows.append(
            dict(
                uid=uid,
                task=q["task"],
                stem=normalized(q),
                pair={a: x[a] * y[a] for a in ARMS},
                single={a: float((x[a] + y[a]).mean()) for a in ARMS},
            )
        )
    assert len(costs) == read(d / "protocol.json")["new"]
    results = {}
    for task in ("HSR", "EOR"):
        g = [r for r in rows if r["task"] == task]
        keys = [r["stem"] for r in g]
        mat = {a: np.stack([r["pair"][a] for r in g]) for a in ARMS}
        totals = {a: float(v.sum() / 720) for a, v in mat.items()}
        assert (
            totals["L"]
            == read(old.parent / "report.json")["stats"][task]["totals"]["LL"]
        )
        tests = {a: contrast(keys, mat["L"] - mat[a]) for a in "UR"}
        results[task] = dict(
            totals=totals,
            tests=tests,
            strict={a: int(v.all(1).sum()) for a, v in mat.items()},
            single={a: sum(r["single"][a] for r in g) for a in ARMS},
        )
        print(task, totals)
    for r in rows:
        r["pair"] = {a: float(x.mean()) for a, x in r["pair"].items()}
    passed = all(
        t["sign_p"] < 0.05 and t["ci95"][0] > 0
        for t in results["HSR"]["tests"].values()
    )
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            complete=True,
            passed=passed,
            calls=len(costs),
            seconds=sum(costs),
            stats=results,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "audit", "report", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "report":
        report(d)
    elif a.cmd == "audit":
        audit(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.supervise(d, list(a.gpu))
    else:
        reader.clean.verify(d)
        pilot.work(d, ARMS, large=False)
