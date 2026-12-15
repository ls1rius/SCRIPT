"""Score only closed paired runs using the original 24 common letter priorities."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_path import predict, read, write, reader
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def stats(keys, delta):
    x = delta.sum(1).astype(int)
    t = inference(keys, x)
    for k in ["net", "pp", "equal_video_pp"]:
        t[k] /= 24
    for k in ["ci", "equal_ci", "leave_one_range"]:
        t[k] = [v / 24 for v in t[k]]
    verify(keys, x, 24, t)
    return t


def gold_labels(baseline):
    old = ROOT / read(baseline / "design.json")["baseline"]
    src = ROOT / read(old / "design.json")["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    return {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}


def guard(d):
    reader.clean.verify(d)
    assert read(d / "control/queue_status.json")["state"] == "complete"
    folder = d / "shards/s0"
    ids = {u for g in read(d / "queries.json").values() for u in g}
    assert (
        len(ids)
        == read(folder / "progress.json")["completed"]
        == read(d / "protocol.json")["questions"]
    )
    assert ids == {p.stem for p in folder.glob("*.json")} - {"progress", "gate"}
    assert read(folder / "gate.json")["delta"] <= 0.05
    return folder


def run(root):
    d = root / "7b"
    f = guard(d)
    cfg = read(root / "design.json")
    labels = gold_labels(ROOT / cfg["baseline"])
    parent = ROOT / cfg["parent"]
    direction = read(parent / "direction.json")
    jobs = read(parent / "inputs.json")
    reuse = read(root / "reuse.json")
    assert len(jobs) == 65 and jobs.keys() == direction.keys() == reuse.keys()
    anchor = read(f / "anchor.json")["matched"]
    assert anchor["original"] == next(iter(reuse.values()))["original"]
    rows = []
    keys = []
    pred = []
    for u, v in jobs.items():
        x = reuse[u]
        y = read(f / (u + ".json"))["M"]
        assert (
            x["presentation"] == v["views"]["Q"]
            and y["presentation"] == v["views"]["M"]
        )
        assert x["tokens"] == y["tokens"]
        pair = np.stack([predict(i, labels[u]) for i in (x, y)])
        ok = (pair == labels[u]).astype(int)
        pred.append(ok)
        keys.append(v["key"])
        rows.append(
            dict(
                uid=u,
                key=v["key"],
                M_hit=direction[u],
                Q=float(ok[0].mean()),
                M=float(ok[1].mean()),
                different=float((pair[0] != pair[1]).mean()),
                tokens=y["tokens"],
            )
        )
    p = np.stack(pred)
    b = np.array(list(map(lambda r: r["M_hit"], rows)), bool)
    hit = np.where(b[:, None], p[:, 1], p[:, 0])
    miss = np.where(b[:, None], p[:, 0], p[:, 1])
    out = dict(
        complete=True,
        hit=float(hit.sum() / 24),
        miss=float(miss.sum() / 24),
        primary=stats(keys, hit - miss),
        secondary=stats(keys, p[:, 1] - p[:, 0]),
        totals=(p.sum((0, 2)) / 24).tolist(),
        gain=float((hit > miss).sum() / 24),
        loss=float((hit < miss).sum() / 24),
        strata={
            name: (p[mask].sum((0, 2)) / 24).tolist()
            for name, mask in [("M_hit", b), ("Q_hit", ~b)]
        },
        rows=rows,
    )
    print(out["hit"], out["miss"], out["primary"]["p"], out["totals"], out["strata"])
    write(root / "report.json", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
