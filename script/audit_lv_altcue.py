"""Rebuild target selections by scalar sorting, verify coverage, then seal the CPU subset."""

import sys, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand_qa import reader, read, write, packets
from script.run_lv_expand import Expanded, sources


def rebuild(keys, texts):
    cos = (
        (keys @ texts.T)
        / np.linalg.norm(keys, axis=1)[:, None]
        / np.linalg.norm(texts, axis=1)
    )
    _, idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    cos = cos[idx][inv.reshape(-1)]
    z = (cos - cos.mean(0)) / cos.std(0).clip(1e-10)
    q = z[:, 0]
    opt = z[:, 1:]
    peak = np.max(opt, axis=1)
    mean = np.mean(opt, axis=1)
    score = dict(Q=q, M=q + peak / 2, A=q + mean / 2, C=q + (peak - mean) / 2)
    order = {a: sorted(range(len(q)), key=lambda j: -s[j]) for a, s in score.items()}
    fixed = order["Q"][:8]
    order["P"] = fixed + [
        j for j in sorted(range(len(q)), key=lambda j: -mean[j]) if j not in fixed
    ]
    return order, mean, q


def audit(d):
    cfg = read(d / "design.json")
    alt = ROOT / cfg["selection"]
    src = ROOT / cfg["source"]
    _, _, dense = sources(src)
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / read(dense / "design.json")["labels"])["rows"]
        if r["interval"] and not r["clock"]
    }
    assert all(reader.sha(alt / (a + ".json")) == cfg[a] for a in ("report", "orders"))
    spec = read(alt / "design.json")
    qa = ROOT / spec["qa"]
    reader.clean.verify(qa)
    prompts = read(qa / "queries.json")
    orders = read(alt / "orders.json")
    rows = {r["uid"]: r for r in read(alt / "report.json")["rows"]}
    jobs = read(alt / "jobs.json")
    with np.load(alt / "text.npz") as z:
        enc = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    out = {}
    hits = {}
    for k, v in read(src / "sealed.json")["results"].items():
        path = src / "states" / k
        assert reader.sha(path) == v["sha"]
        _, ts, _ = packets(path)
        ts = sorted(ts)
        obj = Expanded.restore(path.read_bytes())
        ids = sorted(obj.images.ordinal(i) for i in range(169))
        assert ts == [obj.at(i)[0] / 1000 for i in ids]
        keys = np.array(
            [np.frombuffer(obj.evidence(i)[-768:], np.int8) for i in ids], float
        )
        us = sorted(u for u in jobs if jobs[u]["key"] == k)
        means = {}
        qs = {}
        for u in us:
            prompt = prompts["journal_" + k][u]["prompt"]
            parts = re.split(r"\n\([ABCD]\) ", prompt)
            bits = [parts[0].strip()] + parts[:0:-1]
            assert sorted(bits[1:]) == jobs[u]["text"][1:]
            seq, means[u], qs[u] = rebuild(keys, np.stack([enc[t] for t in bits]))
            for a, o in seq.items():
                assert orders[u]["arms"][a] == o, (u, a)
            if u not in labels:
                continue
            lo, hi = labels[u]
            yy = {
                a: next((i + 1 for i, j in enumerate(o) if lo <= ts[j] < hi), 170)
                for a, o in seq.items()
            }
            assert all(rows[u]["rank"][a] == r for a, r in yy.items())
            if (yy["Q"] <= 16) == (yy["M"] <= 16):
                continue
            views = {a: sorted(ts[j] for j in seq[a][:16]) for a in "QM"}
            hits[u] = int(yy["M"] <= 16)
            out[u] = dict(key=k, sha=v["sha"], prompt=prompt, views=views)
        for i, u in enumerate(us):
            other = us[(i + 1) % len(us)]
            assert orders[u]["other"] == other
            s = qs[u] + means[other] / 2
            assert sorted(range(169), key=lambda j: -s[j]) == orders[u]["arms"]["X"]
    assert len(out) == 65 and sum(hits.values()) == 41
    old = read(ROOT / cfg["old"] / "endpoint_inputs.json")
    assert set(old) & set(out) == {"4707"}
    print(
        out["4707"]["views"]["Q"] == old["4707"]["views"]["E"],
        out["4707"]["views"]["M"] == old["4707"]["views"]["Z"],
    )
    write(d / "inputs.json", out)
    write(d / "direction.json", hits)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
