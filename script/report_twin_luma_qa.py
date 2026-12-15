"""Check sealed selection, reuse, and shared-priority paired differences."""

from pathlib import Path
import sys
from collections import Counter
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_qa import inputs, reader, read, write, ARMS, DESIGN
from script.run_twin_luma import Signal
from script.report_twin_luma import PAIRS, normalized
from script.report_twin_repeat import credit, contrast
from script.audit_twin_ties import metrics


def audit(root):
    src, old, meta = inputs(root)
    d = root / "7b"
    reader.clean.verify(d)
    cv2.setNumThreads(1)
    jobs = read(d / "cases.json")
    stats = Counter()
    protocol = read(d / "protocol.json")
    assert protocol["report"] == reader.sha(src / "report.json")
    rows = {r["uid"]: r for r in read(src / "report.json")["rows"]}
    for idx, (k, c) in enumerate(jobs.items()):
        uid, b = k.rsplit("_", 1)
        q = meta[uid]
        assert (
            c["question"] == q["question"]
            and c["options"] == q["options"]
            and c["untimed"] == ARMS
        )
        frames = np.load(d / "frames" / (k + ".npy"))
        ref = read(old / "shards/s0" / (k + ".json"))["P"]
        for a in ARMS:
            s = Signal.restore((src / "states" / (k + "_" + a)).read_bytes())
            assert s.mode == a
            group = s.read()
            ordered = sorted(sorted(group, key=lambda v: -(v[0][3] // 2**32))[:2])
            ids = [v[0][0] for v in ordered]
            assert ids == rows[uid]["ids"]["AB".index(b)][a]
            for (raw, buf), j in zip(ordered, c["arms"][a], strict=True):
                assert raw[:2] == (c["ordinals"][j], c["times"][j])
                assert np.array_equal(
                    cv2.cvtColor(
                        np.frombuffer(buf, np.uint8).reshape(294, 336),
                        cv2.COLOR_YUV2RGB_I420,
                    ),
                    frames[j],
                )
            if a in c["archived"]:
                assert c["arms"][a] == c["arms"]["CC"] and c["archived"][a] == ref
                stats["reuse"] += int(idx > 0)
        stats["new"] += len({tuple(v) for v in c["arms"].values()}) - int(idx > 0)
    assert len(jobs) == 284 and stats == protocol["counts"]
    write(
        root / "audit.json",
        dict(
            design=DESIGN,
            counts=dict(stats),
            cases=len(jobs),
            manifest=reader.sha(d / "frozen_hashes.json"),
        ),
    )
    print(stats)


def report(root):
    src, old, meta = inputs(root)
    d = root / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    assert reader.sha(d / "frozen_hashes.json") == read(root / "audit.json")["manifest"]
    jobs = read(d / "cases.json")
    rows = read(src / "report.json")["rows"]
    costs = []
    for r in rows:
        uid = r["uid"]
        q = meta[uid]
        vals = []
        for b in "AB":
            k = uid + "_" + b
            out = read(d / "shards/s0" / (k + ".json"))
            assert list(out) == ARMS and len({v["tokens"] for v in out.values()}) == 1
            ref = read(old / "shards/s0" / (k + ".json"))["P"]
            assert out["CC"]["raw"] == ref["raw"]
            seen = {}
            for a, v in out.items():
                assert v["image_tokens"] == 168 and len(v["raw"]) == len(q["options"])
                key = tuple(jobs[k]["arms"][a])
                assert seen.setdefault(key, v["raw"]) == v["raw"]
                if v["seconds"] is not None:
                    costs.append(v["seconds"])
            vals.append(out)
        y, w = [ord(q["answer_" + b]) - 65 for b in "ab"]
        r["score"] = {}
        for a in ARMS:
            x, z = [v[a]["raw"] for v in vals]
            both = credit(x, y) * credit(z, w)
            assert abs(both.mean() - metrics(x, z, y, w)[0]["common_rule"]) < 1e-12
            r["score"][a] = both
    assert len(costs) == read(root / "audit.json")["counts"]["new"]
    stats = {}
    for task in ["HSR", "EOR"]:
        g = [r for r in rows if r["task"] == task]
        keys = [r["stem"] for r in g]
        both = {a: np.stack([r["score"][a] for r in g]) for a in ARMS}
        tests = {a + "-" + b: contrast(keys, both[a] - both[b]) for a, b in PAIRS}
        totals = {a: float(v.sum() / 720) for a, v in both.items()}
        strict = {a: int(v.all(1).sum()) for a, v in both.items()}
        assert (
            totals["CC"]
            == read(old.parent / "report.json")["stats"][task]["correct"]["totals"]["P"]
        )
        strata = {}
        for r in g:
            name = (
                "missing"
                if "hit" not in r
                else "".join(str(sum(r["hit"]["2"][a])) for a in ("CC", "LL"))
            )
            v = strata.setdefault(name, dict(n=0, net=0.0))
            v["n"] += 1
            v["net"] += float((r["score"]["CC"] - r["score"]["LL"]).mean())
        stats[task] = dict(totals=totals, strict=strict, tests=tests, strata=strata)
        print(task, totals, strict)
    for r in rows:
        r["score"] = {a: float(x.mean()) for a, x in r["score"].items()}

    def passed(key):
        t = stats["HSR"]["tests"][key]
        return t["ci95"][0] > 0 and t["sign_p"] < 0.05

    write(
        root / "report.json",
        dict(
            design=DESIGN,
            complete=True,
            passed=passed("CC-LL"),
            within=passed("CC-CL") and passed("LC-LL"),
            seconds=sum(costs),
            calls=len(costs),
            mean=float(np.mean(costs)),
            std=float(np.std(costs)),
            stats=stats,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    {"audit": audit, "report": report}[sys.argv[1]](Path(sys.argv[2]))
