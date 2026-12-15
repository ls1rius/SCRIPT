"""Causal counterfactual eviction updates sharing identical Key8 live slots."""

from pathlib import Path
from multiprocessing import Pool
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.eviction_action_prototypes import DESIGN, read, reader, write
from script_core.eviction_quarter import PENDING, COUNT, POLICIES, contrasts, update
from script_core.packet_key8 import HEADER, ROOM, fit, Key8
from script_core.live_index import tape
from script_core.stream_merge import admit
from script_core.nested_memory import rank
from script_core.evicted_stream import read_history
from script.check_evicted_controls import extend, inference
from script.run_evicted_keys import restore


def replay(job):
    root, k, sha = job
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    prot = np.load(root / "actions.npy")
    path = src / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(path) == sha
    with np.load(path) as z:
        idx, keys, ts = z["idx"], z["keys"], z["ts"]
    live = []
    stores = {a: bytearray(PENDING.size + COUNT.size) for a in POLICIES}
    free = j = 0
    trace = bytearray()
    remaining = []
    labels = np.zeros(33, int)
    with (src / "gpu/tapes" / k).open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            if not admit(i):
                continue
            stamp = HEADER.unpack_from(p)[0]
            assert i == idx[j] and stamp == ts[j]
            room = ROOM - len(fit(p, ROOM))
            free += room
            live.append((rank(i), room, stamp, keys[j]))
            if len(live) > 192:
                victim = max(range(192), key=lambda l: live[l][0])
                assert 0 < victim < 192 and live[victim][0] > rank(i)
                action, novelty, label = contrasts(
                    [entry[3] for entry in live[victim - 1 : victim + 2]], prot
                )
                labels[label] += 1
                _, space, old, key = live.pop(victim)
                free -= space
                code = COUNT.pack(old) + np.packbits(key >= 0).tobytes()
                trace.extend(code)
                for a, store in stores.items():
                    update(store, a, code, action, novelty)
                remaining.append(free - max(map(len, stores.values())))
            elif len(live) == 192:
                remaining.append(free - PENDING.size - COUNT.size)
            j += 1
    assert min(remaining) >= 0 and j == len(idx)
    # Audit trace never used to choose a checkpoint. Scratch lives in the
    # unfilled slots before initialization and in JPEG padding thereafter.
    data = (ROOT / cfg["history"] / "states" / k).read_bytes()
    assert trace == read_history(data)
    bank, _, _ = restore(data)
    assert [v[2] / 1000 for v in live] == bank.times()
    assert np.array_equal([v[3] for v in live], bank.matrix())
    for a, store in stores.items():
        assert COUNT.unpack_from(store, PENDING.size)[0] == (j - 192) // 4
        (root / "logs" / (k + "." + a)).write_bytes(store)
    return k, dict(
        free=min(remaining),
        evictions=j - 192,
        writes=(j - 192) // 4,
        labels=labels.tolist(),
        size=len(stores["I"]),
    )


def routes(bank, text, raw):
    n = COUNT.unpack_from(raw, PENDING.size)[0]
    a = np.frombuffer(
        raw, dtype=[("ms", "<u4"), ("code", "u1", 96)], offset=PENDING.size + 4
    )
    assert len(a) == n >= 4
    a = a[np.argsort(a["ms"])]
    t = a["ms"] / 1000
    h = np.unpackbits(a["code"], axis=1).astype(float) * 2 - 1
    ext = np.argsort(-(text @ h.T), kind="stable")[:, :4]
    live = np.array(bank.times())
    x = bank.matrix().astype(np.float32)
    ids = np.argsort(
        -(text @ (x / np.linalg.norm(x, axis=1, keepdims=True)).T), kind="stable"
    )[:, :12]
    chosen = [
        sorted(live[extend(live, b, t[e])].tolist())
        for b, e in zip(ids, ext, strict=True)
    ]
    return chosen, t


def main(root):
    assert reader.sha(root / "design.json") == DESIGN
    assert reader.sha(root / "actions.npy") == read(root / "actions.json")["sha"]
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    jobs = [(root, k, v["inputs"]) for k, v in read(src / "routes.json").items()]
    (root / "logs").mkdir(exist_ok=True)
    with Pool(6) as pool:
        meta = dict(pool.imap(replay, jobs))
    write(root / "metrics.json", meta)
    ref = {r["uid"]: r for r in read(ROOT / cfg["history"] / "nearest.json")["rows"]}
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    rows = []
    for k in meta:
        bank = Key8.restore((src / "banks" / (k + ".K")).read_bytes())
        with np.load(src / "gpu/shards/s0" / (k + ".npz")) as z:
            text, uids = z["text"], z["uids"].tolist()
        choices = {
            a: routes(bank, text, (root / "logs" / (k + "." + a)).read_bytes())
            for a in POLICIES
        }
        for i, u in enumerate(uids):
            if u not in ref:
                continue
            assert ref[u]["key"] == k
            lo, hi = labels[u]
            hit = lambda seq: int(any(lo <= v < hi for v in seq))
            row = dict(key=k, uid=u, K=ref[u]["K"], N=ref[u]["nearest"])
            for a, (chosen, times) in choices.items():
                row[a] = hit(chosen[i])
                row[a + "_stored"] = hit(times)
            rows.append(row)
    assert len(rows) == 1089 and len(meta) == 83
    keys = np.array([r["key"] for r in rows])
    totals = {a: sum(r[a] for r in rows) for a in rows[0] if a not in ("key", "uid")}
    tests = {}
    for a, b in [("I", "F"), ("I", "A"), ("A", "F")] + [
        (a, b) for a in POLICIES for b in ("K", "N")
    ]:
        z = np.array([r[a] - r[b] for r in rows])
        tests[a + "_" + b] = dict(
            inference(keys, z), gain=int(sum(z > 0)), loss=int(sum(z < 0))
        )
    passed = all(tests[a]["ci"][0] > 0 and tests[a]["p"] < 0.05 for a in ["I_F", "I_A"])
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            design=DESIGN,
            complete=True,
            passed=passed,
            totals=totals,
            tests=tests,
            rows=rows,
        ),
    )
    print(totals, tests["I_F"], tests["I_A"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
