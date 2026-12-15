"""Score VQ queries on closed snapshots. Never retrieve from the capture archive."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.prepare_instance_vq import collect, reader, write, read, DESIGN
from script_core.instance_bank import InstanceBank, unit, links, SIZE, spread, SLOTS
from script.report_mid_ties import inference


def retrieve(state, query):
    t, prev, x = zip(*(state.at(i) for i in range(state.n)))
    assert list(t) == list(range(0, state.n * 1000, 1000))
    assert prev[0] == (255,) * 4 and all(
        links(x[i - 1], x[i]) == prev[i] for i in range(1, state.n)
    )
    scores = np.stack(x).astype(float) @ unit(query.astype(float)).T
    T, V, B = scores.transpose(2, 0, 1)
    H = (T + V) / 2
    linked = H[:, 1:].copy()
    runs = np.ones(linked.shape, int)
    for i, pointers in enumerate(prev):
        for j, p in enumerate(pointers):
            if p != 255:
                runs[i, j] += runs[i - 1, p]
                linked[i, j] += linked[i - 1, p]
    values = {
        "T": T[:, 1:],
        "V": V[:, 1:],
        "C": ((T + B) / 2)[:, 1:],
        "H": H[:, 1:],
        "L": (H[:, 1:] + linked / runs) / 2,
        "Gt": T[:, :1],
        "Gv": V[:, :1],
    }
    live = set(spread(state.n, SLOTS))
    routes = {}
    for name, z in values.items():
        v = z.max(axis=1)
        best = sorted(range(len(v)), key=lambda i: (-v[i], -i))
        choice = [i for i in best if i in live][:8]
        j = int(z[best[0]].argmax())
        routes[name] = dict(
            time=best[0], region=j if z.shape[1] > 1 else None, live=choice
        )
    return routes, dict(
        links=int((runs > 1).sum()), longest=int(runs.max()), regions=int(runs.size)
    )


def matches(case, i):
    stamp = case["start"] + 30 * i
    return [box for box in case["track"] if abs(stamp - box["video_frame_number"]) <= 3]


def quadrant(box):
    right = (box["x"] + box["width"] / 2) >= box["original_width"] / 2
    bottom = (box["y"] + box["height"] / 2) >= box["original_height"] / 2
    return 2 * int(bottom) + int(right)


def score(case, routes):
    assert all(0 <= v["time"] * 30 < case["limit"] for v in routes.values())
    result = {}
    for name, v in routes.items():
        hits = matches(case, v["time"])
        result[name] = int(bool(hits))
        if v["region"] is not None:
            result[name + "_center"] = int(
                any(quadrant(b) == v["region"] for b in hits)
            )
        result[name + "_8"] = int(any(matches(case, i) for i in v["live"]))
        result[name + "_live"] = int(bool(matches(case, v["live"][0])))
    result["sampled"] = int(any(matches(case, i) for i in range(case["n"])))
    result["stored"] = int(any(matches(case, i) for i in spread(case["n"], SLOTS)))
    return result


def stats(rows):
    keys = np.array([r["video"] for r in rows])
    totals = {a: sum(r["hits"][a] for r in rows) for a in rows[0]["hits"]}
    tests = {}
    for a, b in [
        ("H", "T"),
        ("H", "C"),
        ("H", "V"),
        ("L", "H"),
        ("H", "H_live"),
        ("V", "Gv"),
        ("T", "Gt"),
        ("H_8", "T_8"),
        ("H_center", "T_center"),
        ("H_center", "C_center"),
    ]:
        z = np.array([r["hits"][a] - r["hits"][b] for r in rows])
        tests[a + "-" + b] = dict(
            inference(keys, z), gain=int(sum(z > 0)), loss=int(sum(z < 0))
        )
    return dict(n=len(rows), videos=len(set(keys)), totals=totals, tests=tests)


def run(root):
    cases = collect(root)
    assert cases == read(root / "cases.json")
    d = root / "gpu"
    reader.clean.verify(d)
    out = d / "shards/s0"
    assert (
        read(d / "control/queue_status.json")["state"] == "complete"
        and read(out / "progress.json")["phase"] == "done"
    )
    hashes = read(out / "states.json")
    capture = read(root / "capture.json")
    with np.load(out / "queries.npz") as z:
        ids = z["ids"].tolist()
        assert sorted(cases) == ids
        queries = np.concatenate((z["text"][:, None, :], z["crops"]), axis=1)
    rows = []
    audited = {}
    for uid, q in zip(ids, queries, strict=True):
        case = cases[uid]
        name = case["clip"] + "_" + str(case["n"]) + ".bin"
        path = out / name
        assert reader.sha(path) == hashes[name] and path.stat().st_size == SIZE
        state = InstanceBank(path.read_bytes())
        assert (
            state.n == case["n"] and (state.n - 1) * 30 < case["limit"] <= state.n * 30
        )
        routes, info = retrieve(state, q)
        if name not in audited:
            live = set(spread(state.n, SLOTS))
            for i in range(state.n):
                ref = state.evidence(i)
                assert (ref is not None) == (i in live)
                if ref:
                    assert ref[0] == i * 1000 and ref[1][:2] == b"\xff\xd8"
            audited[name] = info
        crop = capture[case["crop_clip"]]["crops"][uid]
        rows.append(
            dict(
                uid=uid,
                video=case["video"],
                overlap=crop["overlap"],
                routes=routes,
                hits=score(case, routes),
            )
        )
    assert audited.keys() == hashes.keys()
    s = stats(rows)
    clean = stats([r for r in rows if not r["overlap"]])
    assert s["n"] == 182 and clean["n"] == 176
    passed = all(
        s["tests"][a]["ci"][0] > 0 and s["tests"][a]["p"] < 0.05 for a in ["H-T", "H-C"]
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            at=reader.now(),
            passed=passed,
            design=DESIGN,
            code=reader.sha(Path(__file__)),
            bytes=SIZE,
            states=audited,
            stats=s,
            nonoverlap=clean,
            rows=rows,
        ),
    )
    print(passed, s["totals"], s["tests"]["H-T"], s["tests"]["H-C"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
