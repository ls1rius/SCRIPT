"""Precompute exact pixel equivalence and read-quality diagnostics without consulting QA scores."""

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_adaptive_quality import WebGrid, inputs, load, metrics
from script.replay_prefix_credits import (
    ARMS,
    DESIGN,
    CreditBank,
    Key8,
    read,
    reader,
    write,
)
from script.replay_quality import CLASSES


def one(args):
    root, src, web, k, part, qs, cur, prev, saved = args
    orig = Key8.restore((part / "banks" / k).read_bytes())
    _, t, images = load(
        Path(read(part / "protocol.json")["source"]) / "source" / (k + ".original"),
        True,
    )
    assert orig.times() == t
    banks = {"base": orig}
    for a, cls in CLASSES.items():
        path = src / a / k
        assert reader.sha(path) == prev["hashes"][a]
        banks[a] = cls.restore(path.read_bytes())
    path = web / "banks" / k
    assert reader.sha(path) == read(web / "hashes.json")[k]["sha"]
    webbank = WebGrid.restore(path.read_bytes())
    webidx = np.searchsorted(webbank.times(), t)
    assert np.array_equal(np.array(webbank.times())[webidx], t)
    for a in ARMS:
        path = root / a / k
        assert reader.sha(path) == cur[a]["sha"]
        banks[a] = CreditBank.restore(path.read_bytes())
        assert np.array_equal(banks[a].matrix(), orig.matrix())
    assert all(b.times() == t for b in banks.values())
    digests = {a: [] for a in [*banks, "web192"]}
    errors = {a: [] for a in [*ARMS, "uniform"]}
    flags = {a: cur[a]["upgraded"] for a in ARMS}
    for i, img in enumerate(images):
        ref = np.asarray(img, dtype=np.float64)
        for a, fingerprints in digests.items():
            rgb = banks[a].image(i) if a != "web192" else webbank.image(int(webidx[i]))
            assert rgb.mode == "RGB" and rgb.size == img.size
            fingerprints.append(hashlib.sha256(rgb.tobytes()).hexdigest())
            if a in errors:
                errors[a].append(float(np.mean((ref - np.asarray(rgb)) ** 2)))
        for a in ARMS:
            if not flags[a][i]:
                assert digests[a][i] == digests["uniform"][i]
            if flags[a][i] and saved["flags"]["adaptive"][i]:
                assert digests[a][i] == digests["adaptive"][i]
    assert np.allclose(errors["uniform"], saved["mse"]["uniform"])
    rows = {}
    for u, q in qs.items():
        loc = saved["rows"][u]
        assert [t[i] for i in loc["pos"]] == q["selections"]["low192"]
        hashes = {a: tuple(v[j] for j in loc["pos"]) for a, v in digests.items()}
        reuse = {}
        available = ["uniform", "base", "web192", "adaptive", "random"]
        for a in ARMS:
            reuse[a] = next((b for b in available if hashes[b] == hashes[a]), None)
            available.append(a)
        rows[u] = {**loc, "reuse": reuse}
    return k, {"rows": rows, "mse": errors, "flags": flags, "rgb_sha": digests}


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    s = read(src / "design.json")
    web = (ROOT / s["web"]).resolve()
    fidelity = read(src / "fidelity.json")
    rec = read(root / "replay.json")["records"]
    prev = read(src / "replay.json")["records"]
    jobs = [
        (root, src, web, k, part, qs, rec[k], prev[k], fidelity["records"][k])
        for k, (_, part, qs) in inputs(ROOT / s["source"]).items()
    ]
    with ProcessPoolExecutor(8) as pool:
        records = dict(pool.map(one, jobs))
    res = {scope: metrics(records, scope) for scope in ("all", "pos", "inside")}
    assert (
        len(records) == 83
        and res["all"]["n"] == 15936
        and res["pos"]["n"] == 17536
        and res["inside"]["n"] == 2255
    )
    res["reuse"] = {
        a: sum(
            bool(q["reuse"][a]) for r in records.values() for q in r["rows"].values()
        )
        for a in ARMS
    }
    print(res, flush=True)
    write(
        root / "fidelity.json",
        {"at": reader.now(), "complete": True, **res, "records": records},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
