"""Verify actual reader inputs from a compact state and compare coverage by stem."""

from pathlib import Path
import itertools, sys
import cv2
import numpy as np
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_small import inputs, read, reader, write, Luma, MODES, DESIGN
from script.run_twin_edge import metadata
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def summarize(task, rows):
    subset = [r for r in rows if r["task"] == task]
    ann = [r for r in subset if "coverage" in r]
    diff = np.array([r["L"] - r["C"] for r in ann])
    keys = [r["stem"] for r in ann]
    test = inference(keys, diff)
    verify(keys, diff, 1, test)
    return dict(
        n=len(ann),
        qa=sum(r["credit"] for r in subset),
        test=test,
        joint={a: sum(r[a] for r in ann) for a in ("L", "C")},
        intervals=sum(r["count"] for r in ann),
        crossing={a: sum(r["ends"][a] for r in ann) for a in MODES},
        hits={a: sum(sum(r["coverage"][a]) for r in ann) for a in MODES},
    )


def run(root):
    lu, _, src, pt = inputs(root)
    seal = read(root / "sealed.json")
    assert seal["design"] == DESIGN and reader.sha(root / "records.json") == seal["sha"]
    records = read(root / "records.json")
    assert (
        reader.sha(root / "read-design.json")
        == "a2a4668c1c360b57915d8c412f59cef17b9950e0e510e5f0fed5d69203880089"
    )
    cfg = read(root / "read-design.json")
    qa = ROOT / cfg["qa"]
    d = qa / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert reader.sha(d / "frozen_hashes.json") == cfg["manifest"]
    assert reader.sha(qa / "report.json") == cfg["sha"]
    assert read(d / "protocol.json")["report"] == reader.sha(lu / "report.json")
    reader.clean.verify(d)
    cases = read(d / "cases.json")
    refs = {r["uid"]: r for r in read(pt / "ranks.json")["rows"]}
    answers = {r["uid"]: r for r in read(qa / "report.json")["rows"]}
    cv2.setNumThreads(1)
    rows = []
    matched = 0
    for uid, q in metadata(src).items():
        ann = q["evidence_intervals"]
        r = dict(uid=uid, task=q["task"])
        if ann:
            r.update(
                stem=refs[uid]["stem"],
                count=sum(len(ann[b]) for b in "AB"),
                C=refs[uid]["Pfull"],
                coverage={a: [] for a in MODES},
                ends=dict.fromkeys(MODES, 0),
            )
        tops = []
        for b in "AB":
            k = uid + "_" + b
            case = cases[k]
            assert (
                case["question"] == q["question"]
                and case["options"] == q["options"]
                and "LL" in case["untimed"]
            )
            score = read(d / "shards/s0" / (k + ".json"))["LL"]
            assert score["image_tokens"] == 168
            tops.append(
                (
                    {i for i, x in enumerate(score["raw"]) if x == max(score["raw"])},
                    ord(q["answer_" + b.lower()]) - 65,
                )
            )
            for a, (hz, phase) in MODES.items():
                rec = records[k]["arms"][a]
                f = root / "states" / (k + "_" + a)
                assert reader.sha(f) == rec["sha"]
                s = Luma.restore(f.read_bytes())
                assert s.header[1].rstrip(b"\0").decode() == k and s.header[2:5] == (
                    hz,
                    phase,
                    True,
                )
                log = [s.at(i) for i in range(s.header[5])]
                selected = {}
                for j in np.argsort([-v[1] for v in log[1:]], kind="stable").tolist():
                    selected.setdefault(j // hz, j)
                ids = sorted(list(selected.values())[:2])
                assert ids == rec["ids"] == [r[0] for r in sorted(s.winners())]
                times = [log[i][0] for i in ids]
                assert times == rec["times"] and max(times) < q["t_query"]
                if ann:
                    r["coverage"][a].append(
                        int(all(any(lo <= t <= hi for t in times) for lo, hi in ann[b]))
                    )
                    r["ends"][a] += sum(
                        any(log[j][0] <= hi < log[j + 1][0] for j in ids)
                        for _, hi in ann[b]
                    )
                if a == "four":
                    x = np.load(d / "frames" / (k + ".npy"))
                    for j, ((i, t, _), buf) in zip(
                        case["arms"]["LL"], s.read(), strict=True
                    ):
                        assert (i, t) == (case["ordinals"][j], case["times"][j])
                        assert np.array_equal(
                            x[j],
                            cv2.cvtColor(
                                np.frombuffer(buf, np.uint8).reshape(294, 336),
                                cv2.COLOR_YUV2RGB_I420,
                            ),
                        )
                        matched += 1
        if ann:
            r["L"] = int(all(r["coverage"]["even"] + r["coverage"]["odd"]))
        r["credit"] = float(
            np.mean(
                [
                    all(next(j for j in p if j in top) == y for top, y in tops)
                    for p in itertools.permutations(range(len(q["options"])))
                ]
            )
        )
        assert abs(answers[uid]["score"]["LL"] - r["credit"]) < 1e-10
        rows.append(r)
    results = {task: summarize(task, rows) for task in ["HSR", "EOR"]}
    assert matched == 568 and len(rows) == 142
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            seal=reader.sha(root / "sealed.json"),
            read_design=reader.sha(root / "read-design.json"),
            matched=matched,
            stats=results,
            rows=rows,
        ),
    )
    print(results)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
