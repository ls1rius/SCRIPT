"""Direct crop checks on all selected peaks, then paired evaluation."""

from pathlib import Path
from collections import Counter
import sys, io
import cv2, numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_instance_mask import read, write, sources, reader, InstanceBank, DESIGN
from script.check_instance_swap import inside, pval
from script.report_mid_ties import exact_flip


def verify(img, tpl, peak, group):
    x, y, w, h = peak["box"]
    assert peak["point"] == [(x + w / 2) / 336, (y + h / 2) / 196]
    pixels = img[y : y + h, x : x + w]
    target = cv2.resize(tpl, (w, h))
    if group == "full":
        select = np.arange(h * w)
    else:
        dist = np.maximum.outer(
            np.abs((2 * np.arange(h) + 1 - h) * w),
            np.abs((2 * np.arange(w) + 1 - w) * h),
        )
        seq = np.lexsort((np.arange(w * h), dist.flatten()))
        n = h * w // 2
        select = seq[:n] if group == "inner" else seq[-n:]

    def centered(p):
        c = p.reshape(-1, 3)[select].astype(float)
        return c - c.mean(axis=0)

    a, b = centered(pixels), centered(target)
    score = (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b))
    assert abs(peak["score"] - score) < 1e-9


def contrast(delta):
    x = delta.reshape(-1, 2).sum(1)
    sims = np.random.default_rng(1213).choice(x, (10000, len(x))).mean(axis=1) * 50
    p = exact_flip(x.tolist())
    assert p == pval(x)
    return dict(
        net=int(x.sum()),
        pp=float(x.mean() * 50),
        ci=np.percentile(sims, [2.5, 97.5]).tolist(),
        p=p,
        positive=int(sum(x > 0)),
        negative=int(sum(x < 0)),
    )


def run(root):
    old, src, cases, _ = sources(root)
    manifest = read(root / "manifest.json")
    rows = []
    counts = Counter()
    prior = read(old / "retrieval.json")["rows"]
    pairs = read(old / "pairs.json")["pairs"]
    assert [u for pair in pairs for u in pair] == [r["uid"] for r in prior]
    assert set(manifest) == {r["uid"] for r in prior}
    f = src / "gpu/shards/s0"
    hashes = read(f / "states.json")
    peak_kib = 0
    cpu = 0
    for last in prior:
        uid = last["uid"]
        p = root / "predictions" / (uid + ".json")
        assert reader.sha(p) == manifest[uid]
        r = read(p)
        assert (
            r["uid"] == uid
            and r["donor"] == last["donor"]
            and r["ids"] == last["indices"]
        )
        peak_kib = max(peak_kib, r["peak_kib"])
        cpu += r["cpu"]
        c = cases[uid]
        p = f / (c["clip"] + "_" + str(c["n"]) + ".bin")
        assert reader.sha(p) == hashes[p.name]
        state = InstanceBank(p.read_bytes())
        frames = []
        for i in r["ids"]:
            ms, jpg = state.evidence(i)
            assert ms == 1000 * i and 30 * i < c["limit"]
            frames.append(np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")))
        row = dict(uid=uid)
        counts["images"] += len(frames)
        name = np.array(r["name"])
        fixed = len(name) - 1 - int(np.argmax(name[::-1]))
        for j, u in enumerate([uid, r["donor"]]):
            tpl = np.load(src / "exemplars" / (u + ".npy"))[0]
            for arm, v in r["peaks"].items():
                hits = []
                for k, peak in enumerate(v[j]):
                    verify(frames[k], tpl, peak, arm)
                    counts["verified"] += 1
                    hits.append(inside(c, r["ids"][k], peak["point"]))
                    if arm == "full":
                        counts["point_changes"] += int(
                            peak["point"] != last["choices"][j]["points"][k]
                        )
                raw = np.array([p["score"] for p in v[j]])
                rank = (name - name.mean()) / max(name.std(), 1e-9) + (
                    raw - raw.mean()
                ) / max(raw.std(), 1e-9)
                idx = len(rank) - 1 - int(np.argmax(rank[::-1]))
                assert idx == r["choices"][arm][j]
                if arm == "full":
                    counts["choice_changes"] += int(idx != last["choices"][j]["fusion"])
                row.setdefault(arm, []).append(
                    dict(
                        joint=hits[idx] or 0,
                        time=int(hits[idx] != None),
                        any=int(any(hits)),
                        name=hits[fixed] or 0,
                    )
                )
        rows.append(row)
    stats = {}
    for metric in ["joint", "time", "any", "name"]:
        d = {}
        for arm in ["full", "inner", "outer"]:
            mat = np.array([[v[metric] for v in r[arm]] for r in rows])
            d[arm] = mat[:, 0] - mat[:, 1]
            stats[arm + metric] = dict(
                own=int(mat[:, 0].sum()), swap=int(mat[:, 1].sum()), **contrast(d[arm])
            )
        stats["interaction" + metric] = contrast(d["inner"] - d["outer"])
    primary = stats["interactionjoint"]
    print(counts, cpu, peak_kib)
    print({k: v for k, v in stats.items() if "joint" in k})
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            manifest=reader.sha(root / "manifest.json"),
            complete=True,
            passed=primary["ci"][0] > 0 and primary["p"] < 0.05,
            cpu=cpu,
            peak_worker_kib=peak_kib,
            counts=counts,
            stats=stats,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
