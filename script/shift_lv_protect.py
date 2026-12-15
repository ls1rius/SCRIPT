"""All temporal rotations of redundancy masks on a fixed set of retrieved keys."""

from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_lv_protect import (
    reader,
    read,
    write,
    sources,
    source,
    Wide,
    HEADER,
    DESIGN,
    rebuild,
)


def offsets(h, add, mask, good):
    n = 16 - len(add)
    fixed = h[: min(8, n)] + add
    if good[fixed].any() or n <= 8 or not good[h[8:]].any():
        return np.full(460, int(good[fixed].any()), np.int8)
    shift = np.arange(460)[:, None]
    fixed_ids = (shift + fixed) % 460
    rest = (shift + h[8:]) % 460
    retained = np.zeros(rest.shape, bool)
    for i in range(8):
        repeat = mask[rest[:, i, None], fixed_ids].any(1)
        if i:
            repeat |= (mask[rest[:, i, None], rest[:, :i]] & retained[:, :i]).any(1)
        retained[:, i] = ~repeat
    # Greedy priority order, fill the remaining quota from the rejected list.
    order = np.argsort(~retained, axis=1, kind="stable")[:, : n - 8]
    return good[h[8:]][order].any(1).astype(np.int8)


def eq(groups):
    _, j = np.unique(groups, axis=0, return_inverse=True)
    j = j.reshape(-1)
    return j[:, None] == j[None, :]


def masks(bank, slots):
    b = b"".join(bank.slot(i)[-384:] for i in slots)
    raw = np.frombuffer(b, np.uint8)
    x = np.column_stack([raw & 15, raw >> 4]).reshape(460, 768).astype(np.float64) - 7
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    records = np.array([bank.at(bank.ordinal(i)) for i in slots])
    obs, conf = records[:, 1:6], records[:, 6:11]
    ok = np.count_nonzero(conf, axis=1) >= 3
    state = np.column_stack([ok, np.where(ok[:, None], conf, obs)])
    return dict(
        V=x @ x.T >= 0.90,
        S=eq(state),
        R=eq(obs),
        F=eq(conf) & ok[:, None] & ok[None, :],
    )


def run(root):
    assert (
        reader.sha(root / "shift-design.json")
        == "01a6f8bdc0e14f20ad8803f3c9dc8c1094d9d2343977212fa0d289017720c637"
    )
    assert read(root / "shift-design.json")["source"] == reader.sha(
        root / "checked.json"
    )
    assert reader.sha(root / "report.json") == read(root / "checked.json")["sha"]
    assert reader.sha(root / "design.json") == DESIGN
    hh = ROOT / read(root / "design.json")["source"]
    _, bits, rs = sources(hh)
    _, _, spec, _ = source(rs)
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    refs = read(root / "report.json")["rows"]
    control = {r["uid"]: r["shift"] for r in read(root / "checked.json")["rows"]}
    totals = {a: [] for a in "VSRF"}
    temporal = [0, 0]
    dist = np.abs(np.subtract.outer(np.arange(460), np.arange(460)))
    size = []
    t = time.process_time()
    for key, v in sorted(read(hh / "metrics.json").items()):
        path = hh / "states" / key
        assert reader.sha(path) == v["sha"]
        bank = Wide.restore(path.read_bytes())
        slots = sorted(range(460), key=bank.ordinal)
        times = np.array([HEADER.unpack_from(bank.slot(i), 4)[0] / 1000 for i in slots])
        idx = {v: i for i, v in enumerate(times)}
        mask = masks(bank, slots)
        rows = [r for r in refs if r["key"] == key]
        if not rows:
            continue
        size.append(len(rows))
        for a in totals:
            totals[a].append(np.zeros(460, int))
        for r in rows:
            lo, hi = labels[r["uid"]]
            good = (times >= lo) & (times < hi)
            h = [idx[u] for u in r["times"]["H"]]
            add = [idx[u] for u in r["times"]["W"] if idx[u] not in h]
            for a, m in mask.items():
                z = offsets(h, add, m, good)
                if a in "VS":
                    assert z[0] == r["hits"][a + "U"]
                if a == "V":
                    assert z[230] == control[r["uid"]]
                totals[a][-1] += z
            for j in range(2):
                temporal[j] += int(good[rebuild(h, add, dist <= j + 1)].any())
    assert sum(size) == 1089
    draws = np.random.default_rng(1213).integers(len(size), size=(10000, len(size)))
    results = {}
    for a, arr in totals.items():
        x = np.stack(arr)
        score = x.sum(0)
        diff = x[:, 0] - x[:, 1:].mean(1)
        boot = 100 * diff[draws].sum(1) / np.array(size)[draws].sum(1)
        results[a] = dict(
            zero=int(score[0]),
            mean=float(score[1:].mean()),
            lo=int(score[1:].min()),
            hi=int(score[1:].max()),
            ge=int((score[1:] >= score[0]).sum()),
            ci=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
        print(a, results[a])
        results[a]["scores"] = score.tolist()
    print(temporal)
    write(
        root / "shifts.json",
        dict(
            design=reader.sha(root / "shift-design.json"),
            results=results,
            temporal=temporal,
            cpu=time.process_time() - t,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
