"""Matched block admission, three writer policies and two readouts."""

import argparse, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write import (
    inputs,
    DESIGN,
    read,
    reader,
    write,
    Signal,
    Point,
    SIZE,
)
from script.run_twin_luma_rank import (
    freeze,
    pilot,
    LEASE,
    YUV,
    HEAD,
    INFO,
    start,
    credit,
    contrast,
    normalized,
)

ENTRY = "script/run_twin_luma_write_qa.py"
ARMS = ["PL", "PU", "DL", "DU", "FL", "FU"]


def sources(root):
    old, lu, _, _, meta = inputs(root)
    seal = read(root / "sealed.json")
    assert (
        seal["design"] == DESIGN
        and reader.sha(root / "records.json") == seal["records"]
    )
    return old / "7b", lu, meta, read(root / "records.json")


def path_for(root, lu, k, a, data):
    path = lu / "states" / (k + "_LL") if a == "P" else root / "states" / (k + "_" + a)
    assert path.stat().st_size == SIZE and reader.sha(path) == data[k]["sha"][a]
    return path


def rgb(buf):
    return cv2.cvtColor(
        np.frombuffer(buf, np.uint8).reshape(294, 336), cv2.COLOR_YUV2RGB_I420
    )


def query(path, a, mode, images):
    with path.open("rb") as f:
        m, closed, _, g, *_ = HEAD.unpack(f.read(HEAD.size))
        assert closed and g >= 8 and m == dict(P=b"D", D=b"d", F=b"f")[a]
        h = []
        for j in range(8):
            f.seek(start(j))
            h.append(INFO.unpack(f.read(INFO.size)))
        order = sorted(range(8), key=lambda j: h[j][0])
        chosen = (
            sorted(order, key=lambda j: -(h[j][3] >> 32))[:2]
            if mode == "L"
            else order[1::4]
        )
        ids = []
        for j in sorted(chosen, key=order.index):
            i, t, _, _ = h[j]
            f.seek(start(j) + INFO.size)
            im = rgb(f.read(YUV))
            if i in images:
                assert images[i][0] == t and np.array_equal(im, images[i][1])
            images[i] = (t, im)
            ids.append(i)
        return ids


def prepare(root):
    old, lu, meta, data = sources(root)
    prev = read(old / "cases.json")
    cv2.setNumThreads(1)
    d = root / "7b"
    (d / "frames").mkdir(parents=True)
    cases = {}
    count = 0
    for uid, q in meta.items():
        for b in "AB":
            k = uid + "_" + b
            images = {}
            picks = {
                a: query(path_for(root, lu, k, a[0], data), *a, images) for a in ARMS
            }
            ids = sorted(images)
            arms = {a: [ids.index(i) for i in v] for a, v in picks.items()}
            frames = np.stack([images[i][1] for i in ids])
            c = prev[k]
            assert c["question"] == q["question"] and c["options"] == q["options"]
            before = np.load(old / "frames" / (k + ".npy"))
            scores = read(old / "shards/s0" / (k + ".json"))
            archived = {}
            for mode in "LU":
                anchor = arms["P" + mode]
                ix = c["arms"][mode]
                assert mode in c["untimed"] and [ids[i] for i in anchor] == [
                    c["ordinals"][j] for j in ix
                ]
                assert np.array_equal(frames[anchor], before[ix])
                archived.update(
                    {a: scores[mode] for a, v in arms.items() if v == anchor}
                )
            count += len(
                {tuple(v) for a, v in arms.items() if not cases or a not in archived}
            )
            cases[k] = dict(
                ordinals=ids,
                times=[images[i][0] for i in ids],
                arms=arms,
                untimed=ARMS,
                options=q["options"],
                question=q["question"],
                archived=archived,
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
    old, lu, meta, data = sources(root)
    d = root / "7b"
    reader.clean.verify(d)
    cv2.setNumThreads(1)
    cases = read(d / "cases.json")
    groups = {}
    for uid, q in meta.items():
        r = groups.setdefault(
            q["task"], {a: dict(same=0, hit=0, annotated=0) for a in ARMS}
        )
        for b in "AB":
            k = uid + "_" + b
            c = cases[k]
            frames = np.load(d / "frames" / (k + ".npy"))
            assert (
                c["question"] == q["question"]
                and c["options"] == q["options"]
                and c["untimed"] == ARMS
            )
            for policy in "PDF":
                cls = Signal if policy == "P" else Point
                records = cls.restore(
                    path_for(root, lu, k, policy, data).read_bytes()
                ).read()
                if policy == "P":
                    peaks = [row[0] for row, _ in records]
                else:
                    for peak, (row, _) in zip(peaks, records, strict=True):
                        assert (
                            row[0] == (peak + 1 if policy == "D" else peak // 4 * 4)
                            and row[2] == peak % 4
                        )
                top = sorted(
                    np.argsort([-(v[0][3] >> 32) for v in records], kind="stable")[
                        :2
                    ].tolist()
                )
                for mode, seq in zip("LU", [top, [1, 5]]):
                    a = policy + mode
                    ts = []
                    for j, o in zip(c["arms"][a], seq, strict=True):
                        raw, buf = records[o]
                        assert (
                            raw[:2] == (c["ordinals"][j], c["times"][j])
                            and raw[1] < q["t_query"]
                        )
                        assert np.array_equal(frames[j], rgb(buf))
                        ts.append(raw[1])
                    r[a]["same"] += int(c["arms"][a] == c["arms"]["P" + mode])
                    if q["evidence_intervals"]:
                        r[a]["annotated"] += 1
                        r[a]["hit"] += int(
                            all(
                                any(lo <= t <= hi for t in ts)
                                for lo, hi in q["evidence_intervals"][b]
                            )
                        )
    write(root / "audit.json", dict(design=DESIGN, groups=groups))
    print(groups)


def report(root):
    old, _, meta, _ = sources(root)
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
            ref = read(old / "shards/s0" / (k + ".json"))
            for mode in "LU":
                assert out["P" + mode]["raw"] == ref[mode]["raw"]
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
        for mode in "LU":
            assert (
                totals["P" + mode]
                == read(old.parent / "report.json")["stats"][task]["totals"][mode]
            )
        diffs = {p + "L-" + p + "U": mat[p + "L"] - mat[p + "U"] for p in "PDF"}
        for p in "DF":
            for m in "LU":
                diffs["P" + m + "-" + p + m] = mat["P" + m] - mat[p + m]
            diffs["interaction_" + p] = diffs["PL-" + p + "L"] - diffs["PU-" + p + "U"]
        tests = {k: contrast(keys, v) for k, v in diffs.items()}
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
        for k, t in results["HSR"]["tests"].items()
        if k in ("PL-DL", "PL-FL")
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
