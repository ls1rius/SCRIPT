"""Causal H4 replay. Measure distortion at admission, retire verification data with image."""

from pathlib import Path
from collections import Counter
from multiprocessing import Pool
import time, sys, io
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import inputs, read, reader, write, tape, HEADER, COUNT, SHAPE
from script_core.lv_h4 import H4, H4Large, admit
from script.report_lv_keybits import extract
from script.run_lv_residual import source

DESIGN = "56a88faab3cca8cf6dcb5862c3830bb0bb57ca3e5775b31f7aa3907862e9a2df"


def rgb(data, small):
    ms, n = HEADER.unpack_from(data)
    with Image.open(io.BytesIO(data[8 : 8 + n])) as im:
        assert im.size == (SHAPE if small else (336, 196))
        image = im.convert("RGB")
        if small:
            image = image.resize((336, 196), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.int32)


def replay(job):
    root, k, dense, journal, meta, sha, expected = job
    p = dense / "gpu/shards/s0" / (k + ".npz")
    path = dense / "gpu/tapes" / k
    assert reader.sha(p) == meta["input"] and reader.sha(path) == sha
    with np.load(p) as z:
        ts, x = z["ts"], z["keys"]
    book = (journal / "codebook.bin").read_bytes()
    states = [c(k, book) for c in [H4, H4Large]]
    matrix = states[0].matrix()
    stats = {}
    costs = [0.0, 0.0]
    writes = resumes = 0
    start = time.process_time()
    with path.open("rb") as stream:
        for i, packet in enumerate(tape(stream)):
            assert HEADER.unpack_from(packet)[0] == ts[i]
            qs = []
            for j, s in enumerate(states):
                t = time.process_time()
                qs.append(s.push(packet, x[i], matrix))
                costs[j] += time.process_time() - t
                if i % 503 == 383:
                    states[j] = type(s).restore(s.encode())
                    resumes += 1
            if qs[0] is None:
                assert qs[1] is None
                continue
            assert qs[1] >= qs[0]
            writes += 1
            old = admit(i)
            if i >= COUNT:
                del stats[old]
            original = rgb(packet, False)
            info = []
            keys = []
            for s, q in zip(states, qs):
                data = s.evidence(i)
                ms, n = HEADER.unpack_from(data)
                assert (
                    ms == ts[i]
                    and 0 < n <= s.room - 8
                    and not any(data[8 + n : s.room])
                )
                keys.append(data[s.room :])
                mse = float(np.square(rgb(data, True) - original).mean())
                info.append([q, n, mse])
            assert keys[0] == keys[1]
            stats[i] = info
    assert i + 1 == len(ts) == meta["n"] and len(stats) == COUNT
    out = {}
    for j, (s, a) in enumerate(zip(states, "CL")):
        s.close()
        data = s.encode()
        s = type(s).restore(data)
        assert s.info == (True, writes)
        dest = root / "states" / (k + "." + a)
        dest.write_bytes(data)
        q, n, mse = zip(*(stats[s.ordinal(t)][j] for t in range(COUNT)))
        out[a] = dict(
            sha=reader.sha(dest),
            bytes=len(data),
            size=sum(n),
            quality=dict(Counter(q)),
            mse=float(np.mean(mse)),
            updates=costs[j],
        )
    assert out["C"]["sha"] == expected
    assert states[0].log[4:] == states[1].log[4:]
    for t in range(COUNT):
        assert states[0].ordinal(t) == states[1].ordinal(t)
        assert states[0].slot(t)[-384:] == states[1].slot(t)[-384:]
    return k, dict(
        n=len(ts),
        writes=writes,
        resumes=resumes,
        cpu=time.process_time() - start,
        **out
    )


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    bits = ROOT / cfg["source"]
    assert reader.sha(bits / "report.json") == cfg["sha"]
    hashes = read(bits / "report.json")["hashes"]
    rs = ROOT / read(bits / "design.json")["source"]
    _, mini, _, _ = source(rs)
    _, dense, journal = inputs(mini)
    proto = read(dense / "gpu/protocol.json")["streams"]
    jobs = [
        (root, k, dense, journal, v, proto[k]["sha"], hashes[k]["H"])
        for k, v in read(journal / "metrics.json").items()
    ]
    (root / "states").mkdir()
    rows = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            rows[k] = v
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(rows), planned=len(jobs)),
            )
    assert len(rows) == 83 and sum(v["n"] for v in rows.values()) == 340416
    write(root / "metrics.json", rows)
    diff = np.array([rows[k]["L"]["mse"] - rows[k]["C"]["mse"] for k in sorted(rows)])
    boot = np.random.default_rng(1213).choice(diff, (10000, len(diff))).mean(1)
    ci = np.percentile(boot, [2.5, 97.5]).tolist()
    summary = {
        a: dict(
            mse=float(np.mean([r[a]["mse"] for r in rows.values()])),
            updates=sum(r[a]["updates"] for r in rows.values()),
            jpeg=sum(r[a]["size"] for r in rows.values()),
        )
        for a in "CL"
    }
    totals = {
        k: sum(r[k] for r in rows.values()) for k in ["cpu", "writes", "resumes", "n"]
    }
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            metrics=reader.sha(root / "metrics.json"),
            passed=ci[1] < 0,
            summary=summary,
            totals=totals,
            ci=ci,
            delta=float(diff.mean()),
        ),
    )
    print(summary, totals, ci)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
