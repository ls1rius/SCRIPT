"""Byte-real transcoding of sealed stores. No access to discarded frames."""

from pathlib import Path
from collections import Counter
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_residual import (
    batches,
    source,
    reader,
    read,
    write,
    COUNT,
    ROOM,
    HEADER,
)
from script_core.lv_mini import LOG, META, STRIDE, SIZE
from script_core.lv_keybits import encode, decode, rotate, BITS, unit
from script.report_lv_gap import compare
from script.audit_lv_answers import verify

DESIGN = "e654fc27122e4b7ab50e7e88940c7582ff2cf9fa0e14f4c46cfd35b1c7693073"
BASE = LOG + META.size
OFFSET = STRIDE - 768


def transcode(buf, mode):
    key = np.ndarray((COUNT, 768), np.int8, buf, BASE + OFFSET, (STRIDE, 1))
    payload = encode(key, mode)
    prefix = np.ndarray((COUNT, OFFSET), np.uint8, buf, BASE, (STRIDE, 1))
    codec = np.frombuffer(payload, np.uint8).reshape(COUNT, -1)
    data = buf[:BASE] + np.concatenate([prefix, codec], axis=1).tobytes()
    if mode == "D":
        assert data == buf
        return data
    return b"KB1" + mode.encode() + data[4:]


def extract(data, mode):
    stride = OFFSET + 96 * BITS[mode]
    assert len(data) == BASE + COUNT * stride
    if mode != "D":
        assert data[:4] == b"KB1" + mode.encode()
    order = np.ndarray(COUNT, "<u4", data, BASE, (stride,)).argsort()
    times = np.ndarray(COUNT, "<u4", data, BASE + 4, (stride,))[order] / 1000
    raw = np.ndarray(
        (COUNT, stride - OFFSET), np.uint8, data, BASE + OFFSET, (stride, 1)
    )
    keys = decode(raw[order].tobytes(), mode)
    return times, keys


def check(data, buf, mode):
    stride = OFFSET + 96 * BITS[mode]
    assert data[4:BASE] == buf[4:BASE]
    slots = np.frombuffer(data, np.uint8, offset=BASE).reshape(COUNT, stride)
    original = np.frombuffer(buf, np.uint8, offset=BASE).reshape(COUNT, STRIDE)
    assert np.array_equal(slots[:, :OFFSET], original[:, :OFFSET])
    packed = slots[:, OFFSET:].tobytes()
    if mode == "D":
        return
    bits = BITS[mode]
    indices = np.unpackbits(np.frombuffer(packed, np.uint8), bitorder="little").reshape(
        COUNT, 768, bits
    )
    code = indices.astype(int) @ (2 ** np.arange(bits))
    ref = unit(code.astype(float) - {1: 0.5, 2: 1.5, 4: 7}[bits])
    np.testing.assert_array_equal(ref, decode(packed, mode))
    for i in [0, 193, 383]:
        assert (
            encode(original[i, OFFSET:].view(np.int8), mode)
            == slots[i, OFFSET:].tobytes()
        )


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    prior = ROOT / cfg["source"]
    assert reader.sha(prior / "report.json") == cfg["sha"]
    _, mini, spec, _ = source(prior)
    refs = {r["uid"]: r for r in read(mini / "report.json")["rows"]}
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    enc, dec, err, sizes = Counter(), Counter(), Counter(), {}
    hashes = {}
    rows = []
    for k, s, ids, q in batches(prior):
        buf = s.encode()
        assert len(buf) == SIZE
        choices = {}
        hashes[k] = {}
        for a in BITS:
            t = time.process_time()
            data = transcode(buf, a)
            enc[a] += time.process_time() - t
            sizes[a] = len(data)
            check(data, buf, a)
            import hashlib

            hashes[k][a] = hashlib.sha256(data).hexdigest()
            t = time.process_time()
            times, x = extract(data, a)
            sims = (rotate(q) if a == "H" else q) @ x.T
            choices[a] = times[np.argsort(-sims, kind="stable")[:, :16]]
            dec[a] += time.process_time() - t
            if a == "D":
                base = sims
            err[a] += float(np.abs(sims - base).sum())
        for i, u in enumerate(ids):
            if u not in refs:
                continue
            t = {a: v[i].tolist() for a, v in choices.items()}
            assert t["D"] == refs[u]["times"]["D"]
            lo, hi = labels[u]
            rows.append(
                dict(
                    uid=u,
                    key=k,
                    duration=hi - lo,
                    times=t,
                    hits={
                        a: int(any(lo <= v < hi for v in seq)) for a, seq in t.items()
                    },
                )
            )
    assert len(rows) == 1089
    stats = {}
    for a in BITS:
        d = dict(
            size=sizes[a],
            saved=SIZE - sizes[a],
            mae=err[a] / (1274 * COUNT),
            common=float(
                np.mean([len(set(r["times"][a]) & set(r["times"]["D"])) for r in rows])
            ),
            encoding=enc[a],
            reading=dec[a],
        )
        for group, part in [
            ("all", rows),
            ("short", [r for r in rows if r["duration"] <= 8]),
        ]:
            keys = [r["key"] for r in part]
            z = np.array([r["hits"][a] - r["hits"]["D"] for r in part])
            test = compare(keys, z)
            verify(keys, z, 1, test)
            d[group] = dict(total=sum(r["hits"][a] for r in part), test=test)
        stats[a] = d
        print(
            a,
            d["size"],
            d["mae"],
            d["common"],
            d["all"]["total"],
            d["short"]["total"],
            d["all"]["test"]["ci"],
        )
    h = stats["H"]
    passed = (
        h["saved"] == 147456 and h["common"] >= 12 and h["all"]["test"]["ci"][0] > -2
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            passed=passed,
            stats=stats,
            hashes=hashes,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
