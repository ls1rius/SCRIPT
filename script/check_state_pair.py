"""Independent event arithmetic, raw bank inspection and top-k attribution."""

import argparse
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_nlq_overlap import DATA, NLQ, read, reader, write
from script.check_missed_evidence import exact
from script.report_mid_ties import inference
from script.report_state_pair import attributes


def annotation():
    clips = defaultdict(list)
    for k, v in read(DATA / "uid_to_ego4d.json").items():
        if (DATA / "videos" / (k + ".mp4")).exists():
            clips[v["video_uid"]].append((v["starting_sec"], v["ending_sec"], k))
    by_parent = {}
    for e in read(NLQ / "fho_oscc-pnr_val.json")["clips"]:
        if e["state_change"]:
            vid = e["video_uid"]
            available = [
                v
                for v in clips[vid]
                if v[0] <= e["parent_start_sec"] and e["parent_end_sec"] <= v[1]
            ]
            if available:
                t, _, k = min(available)
                p = e["parent_pnr_frame"]
                by_parent.setdefault((vid, p), (k, p - 30 * t, vid))
    return set(by_parent.values())


def raw(path):
    buf = path.read_bytes()
    assert len(buf) == 1032204 and struct.unpack_from("<I", buf)[0] == 540
    times = []
    for i in range(60):
        offset = 12 + i * 16384
        t, size = struct.unpack_from("<II", buf, offset)
        assert (
            4 <= size <= 16376
            and buf[offset + 8 : offset + 10] == b"\xff\xd8"
            and buf[offset + 6 + size : offset + 8 + size] == b"\xff\xd9"
        )
        assert t % 1000 == 0 and t // 18000 == i // 2
        times.append(t // 1000)
    assert all(b - a == 3 for a, b in zip(times[::2], times[1::2], strict=True))
    return times[::2]


def ranks(scores):
    return sorted(range(30), key=lambda j: (-(scores[2 * j] + scores[2 * j + 1]), j))


def verify(root):
    src = ROOT / read(root / "design.json")["source"]
    w = read(src / "report.json")
    q = read(root / "report.json")
    events = annotation()
    assert len(events) == len(w["rows"]) and events == {
        (r["clip"], r["pnr"], r["video"]) for r in w["rows"]
    }
    banks = {k: raw(src / "replay" / (k + ".bank")) for k in {k for k, _, _ in events}}
    import numpy as np

    mag = {k: np.load(src / "replay" / (k + ".npy"))[:, :, 1].tolist() for k in banks}
    diffs = {a: Counter() for a in ("phase", "motion")}
    for e in w["rows"]:
        k, v = e["clip"], e["video"]
        block, t = divmod((e["pnr"] - 1) // 10, 18)
        ok = set(range(max(0, t - 2), min(15, t + 1)))
        vals = mag[k][block]
        a, b = int(banks[k][block] % 18 in ok), int(vals.index(max(vals)) in ok)
        h = e["hits"]
        assert (15 * a, 15 * b, len(ok)) == (h["learned"], h["motion"], h["phase"])
        for m, delta in diffs.items():
            delta[v] += 15 * a - h[m]
    for m, d in diffs.items():
        assert (
            abs(exact(list(d.values())) - w["stats"]["all"]["comparisons"][m]["p"])
            < 1e-10
        )
    groups = defaultdict(list)
    for (k, p), a in attributes(src).items():
        if a["noun"]:
            groups[k, a["noun"]].append((p, a["uid_match"]))
    assert set(groups) == {(r["clip"], r["noun"]) for r in q["rows"]} and len(
        groups
    ) == len(q["rows"])
    tally = defaultdict(Counter)
    uid = []
    byvideo = Counter()
    logs = {}
    for row in q["rows"]:
        k = row["clip"]
        if k not in logs:
            z = read(root / "gpu/shards/s0" / (k + ".json"))
            for arm, v in z["result"].items():
                assert raw(root / "gpu" / arm / k) == v["starts"]
                if arm == "learned":
                    assert v["starts"] == banks[k]
                v["order"] = list(map(ranks, v["scores"]))
            logs[k] = z
        z = logs[k]
        i = z["nouns"].index(row["noun"])
        targets = sorted(groups[k, row["noun"]])
        flags = {}
        for arm, v in z["result"].items():
            pos = {j + t: b for b, j in enumerate(v["starts"]) for t in range(3)}

            def first(b, order=v["order"][i]):
                return order.index(b) + 1 if b is not None else 31

            rank = [first(pos.get((p - 1) // 10)) for p, _ in targets]
            r = row[arm]
            assert all(int(min(rank) <= n) == r[str(n)] for n in (1, 4, 8, 30))
            assert (
                sum(t <= 8 for t in rank) == r["event"]
                and sum(t <= 30 for t in rank) == r["present"]
            )
            if len(z["nouns"]) > 1:
                valid = {pos.get((p - 1) // 10) for p, _ in targets}
                n = sum(
                    bool(valid.intersection(l[:8]))
                    for j, l in enumerate(v["order"])
                    if j != i
                )
                assert abs(n / (len(z["nouns"]) - 1) - r["other"]) < 1e-10
            same = [t for t, (_, u) in zip(rank, targets, strict=True) if u]
            if same:
                flags[arm] = [
                    int(min(same) <= 8),
                    int(same[0] <= 8),
                    int(min(same) <= 30),
                ]
        if flags:
            uid.append((row["video"], flags))
        a, b = row["learned"], row["motion"]
        byvideo[row["video"]] += a["8"] - b["8"]
        dest = tally[
            ["neither", "motion_only", "learned_only", "both"][2 * a["30"] + b["30"]]
        ]
        dest.update(
            n=1,
            learned=a["8"],
            motion=b["8"],
            gain=int(a["8"] > b["8"]),
            loss=int(a["8"] < b["8"]),
        )
    assert abs(exact(list(byvideo.values())) - q["stats"]["all"]["motion"]["p"]) < 1e-10
    subset = {}
    for i, name in enumerate(["any", "first_chronological", "bank"]):
        y = {a: [f[a][i] for _, f in uid] for a in uid[0][1]}
        subset[name] = {
            "totals": {a: sum(v) for a, v in y.items()},
            "diff": inference(
                np.array([k for k, _ in uid]), np.subtract(y["learned"], y["motion"])
            ),
        }
    out = {
        "sources": [reader.sha(d / "report.json") for d in (src, root)],
        "events": len(events),
        "queries": len(groups),
        "where": tally,
        "uid_n": len(uid),
        "uid": subset,
    }
    write(root / "checked.json", out)
    print(dict(tally), len(uid), subset)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args().out.resolve())
