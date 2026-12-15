"""Independent time-ordered key scan and exact randomized mask diagnostic."""

from pathlib import Path
import sys, math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader, Journal
from script_core.lv_expand import HEADER, LOG, META, STRIDE
from script.report_lv_change_pairs import test


def chance(hits, keep=152, budget=16):
    # Condition on the first selected relevant index and count the earlier negatives selected.
    n = len(hits)
    ways = neg = 0
    for i, hit in enumerate(hits):
        if hit:
            ways += sum(
                math.comb(neg, j) * math.comb(n - i - 1, keep - j - 1)
                for j in range(min(budget, neg + 1))
            )
        else:
            neg += 1
    return ways / math.comb(n, keep)


def run(root):
    assert reader.sha(root / "report.json") == read(root / "audit_design.json")["sha"]
    _, src, dense = sources(root)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    routes = read(base / "routes.json")
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"]
    }
    report = read(root / "report.json")
    ref = {r["uid"]: r for r in report["rows"]}
    assert reader.sha(root / "sealed.json") == report["seal"]
    totals = np.zeros(169, int)
    expected = 0.0
    assigned = {}
    for k, v in read(root / "sealed.json")["results"].items():
        path = root / "states" / k
        assert reader.sha(path) == v["sha"]
        buf = path.read_bytes()
        entries = []
        for j in range(169):
            offset = LOG + META.size + j * STRIDE + 4
            t, n = HEADER.unpack_from(buf, offset)
            assert 0 < n <= STRIDE - 780
            entries.append((t / 1000, offset))
        entries.sort()
        ts = np.array([a for a, _ in entries])
        keys = np.stack(
            [
                np.frombuffer(buf, np.int8, count=768, offset=p + STRIDE - 772)
                for _, p in entries
            ]
        ).astype(float)
        old = Journal.restore((src / "states" / k).read_bytes())
        original = {
            HEADER.unpack_from(old.images.payload(j))[0]
            / 1000: bytes(old.images.payload(j))
            for j in range(152)
        }
        for stamp, p in entries:
            if stamp in original:
                assert buf[p : p + STRIDE - 4] == original[stamp]
        mask = np.isin(ts, list(original))
        assert mask.sum() == 152 and len(set(ts)) == 169
        masks = np.stack([np.roll(mask, i) for i in range(169)])
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids = z["uids"].tolist()
            scores = z["text"].astype(float) @ keys.T / np.linalg.norm(keys, axis=1)
        for u, line in zip(ids, scores, strict=True):
            if u not in labels:
                continue
            order = np.argsort(-line, kind="stable")
            a = order[mask[order]][:16]
            b = order[:16]
            times = dict(U=ts[a].tolist(), E=ts[b].tolist())
            assigned[u] = dict(key=k, times=times)
            if not labels[u]:
                continue
            r = ref[u]
            assert all(sorted(times[j]) == sorted(r["times"][j]) for j in "UE"), u
            lo, hi = labels[u]
            hit = (lo <= ts) & (ts < hi)
            for key, idx in [
                ("U", a),
                ("E", b),
                ("old", mask),
                ("stored", slice(None)),
            ]:
                assert r[key] == int(hit[idx].any())
            expected += chance(hit[order])
            ranked = masks[:, order]
            totals += np.any((ranked.cumsum(1) <= 16) & ranked & hit[order], axis=1)
    assert len(assigned) == 1096 and totals[0] == 417
    delta = test(
        [r["key"] for r in ref.values()], [r["E"] - r["U"] for r in ref.values()]
    )
    assert all(delta[z] == report["test"][z] for z in ("p", "net", "gain", "loss"))
    write(root / "assignments.json", assigned)
    out = dict(
        sha=reader.sha(root / "assignments.json"),
        uniform=expected,
        rotated=totals.tolist(),
        new_store_hits=sum(r["E"] and not r["old"] for r in ref.values()),
    )
    print(expected, totals.min(), totals.mean(), totals.max(), out["new_store_hits"])
    write(root / "audit.json", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
