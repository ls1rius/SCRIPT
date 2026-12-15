"""Posthoc only: shared eight-image inputs, different admission schedules and byte counts."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_edge import read, write, reader, source, metadata
from script.audit_twin_scale import paired
from script.audit_twin_ties import metrics, normalized


def run(edge, joint):
    meta = metadata(source(edge))
    data = []
    for d in [edge, joint]:
        reader.clean.verify(d / "7b")
        assert read(d / "7b/control/queue_status.json")["state"] == "complete"
        data.append(
            (
                read(d / "7b/cases.json"),
                {r["uid"]: r for r in read(d / "report.json")["rows"]},
            )
        )
    common = 0
    bytes_used = [read(x / "7b/protocol.json")["bytes"] for x in (edge, joint)]
    rows = []
    for uid, q in meta.items():
        results = []
        same_images = 0
        for b in "AB":
            k = uid + "_" + b
            c, d = [v[0][k] for v in data]
            assert all(c[f] == d[f] == q[f] for f in ("options", "question"))
            assert (
                c["n"] == d["n"]
                and c["untimed"] == list("PDF")
                and d["untimed"] == ["V"]
            )
            scores = {}
            arr = {}
            for root, case in [(edge, c), (joint, d)]:
                pictures = np.load(root / "7b/frames" / (k + ".npy"))
                views = read(root / "7b/shards/s0" / (k + ".json"))
                for a, idx in case["arms"].items():
                    assert idx == sorted(set(idx)) and len(idx) == 8
                    for j in idx:
                        no = case["ordinals"][j]
                        if no in arr:
                            assert np.array_equal(arr[no], pictures[j])
                            if a == "V":
                                common += 1
                        arr[no] = pictures[j]
                    scores[a] = views[a]
            assert len({v["tokens"] for v in scores.values()}) == 1
            assert all(v["image_tokens"] == 672 for v in scores.values())
            results.append(scores)
        y, z = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        r = dict(uid=uid, task=q["task"], stem=normalized(q))
        ballots = {}
        for a in "PDFV":
            x, w = [s[a]["raw"] for s in results]
            val, ballots[a] = metrics(x, w, y, z)
            ref = (
                data[0][1][uid]["correct"][a]
                if a != "V"
                else data[1][1][uid]["results"]["V"]["common_rule"]
            )
            assert val["common_rule"] == ref
            r[a] = ref
        for a in "PDF":
            r[a + "_gain"] = float((ballots[a] & ~ballots["V"]).mean())
            r[a + "_loss"] = float((~ballots[a] & ballots["V"]).mean())
        rows.append(r)
    stats = {}
    for task in ("HSR", "EOR", "all"):
        s = [r for r in rows if task == "all" or r["task"] == task]
        tests = {
            a: dict(
                paired([r["stem"] for r in s], [r[a] - r["V"] for r in s]),
                gain=sum(r[a + "_gain"] for r in s),
                loss=sum(r[a + "_loss"] for r in s),
            )
            for a in "PDF"
        }
        totals = {a: sum(r[a] for r in s) for a in "PDFV"}
        stats[task] = dict(tests=tests, totals=totals)
        print(
            task,
            totals,
            [
                (a, t["sign_p"], t["ci95"], t["gain"], t["loss"])
                for a, t in tests.items()
            ],
        )
    write(
        edge / "spread_posthoc.json",
        dict(at=reader.now(), common=common, bytes=bytes_used, stats=stats, rows=rows),
    )
    print(common, bytes_used)


if __name__ == "__main__":
    run(*[Path(x).resolve() for x in sys.argv[1:]])
