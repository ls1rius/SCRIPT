"""Fresh causal 4Hz replay with a separate, evaluation-only score checker."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, hashlib, time
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_edge import source, frames, Ledger, read, reader, write, Edge
from script_core.twin_luma import Signal, MODES, unpack, Y, SIZE

DESIGN = "08ccd09d90fa81bcd792195c378f87d82e2cdef175c2fec8359475b5a752cfc3"


def replay(job):
    root, edge, src, k, check, digest, sha, ref = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    codes = src / "gpu/shards/s0" / (k + ".bin")
    assert reader.sha(path) == sha and reader.sha(codes) == digest
    ledger = Ledger(codes.read_bytes())
    banks = {a: Signal(a) for a in MODES}
    cpu = dict.fromkeys(MODES, 0.0)
    verify = []
    begin = time.process_time()
    for i, (t, rgb) in enumerate(frames(path, check["end"])):
        _, ts, _, _, key = ledger.at(i)
        assert t == ts and t < check["end"]
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(image).hexdigest() == ref["fingerprints"][i]
        for a, s in banks.items():
            t0 = time.process_time()
            s.push(t, image, None if a == "LL" else key)
            cpu[a] += time.process_time() - t0
            if i == 31:
                banks[a] = Signal.restore(s.data)
        y = np.frombuffer(image, np.uint8, Y)
        z = np.frombuffer(key, np.uint8)
        if i:
            verify.append(
                dict(
                    C=int(np.unpackbits(z ^ old_z).sum()),
                    L=int(cv2.norm(y, old_y, cv2.NORM_L1)),
                )
            )
        old_y, old_z = y, z
    assert i + 1 == ledger.n == check["n"] >= 32
    blocks = [range(j, min(j + 4, len(verify))) for j in range(0, len(verify), 4)]
    previous = edge / "states" / (k + "_P.bin")
    assert reader.sha(previous) == ref["arms"]["P"]["sha"]
    anchor = Edge.restore(previous.read_bytes())
    results = {}
    for a, s in banks.items():
        s.close()
        path = root / "states" / (k + "_" + a)
        path.write_bytes(s.data)
        s = Signal.restore(path.read_bytes())
        assert s.mode == a and s.header[1] and s.header[3] == len(blocks)
        scores = [max(verify[j][a[0]] for j in block) for block in blocks]
        admitted = sum(
            sum(q >= v for q in scores[:j]) < 8 for j, v in enumerate(scores)
        )
        copies = sum(
            all(verify[t][a[1]] < verify[j][a[1]] for t in range(b.start, j))
            for b in blocks
            for j in b
        )
        assert s.header[4:6] == (admitted, copies)
        chosen = sorted(range(len(blocks)), key=lambda j: -scores[j])[:8]
        entries = []
        for (raw, buf), g in zip(s.read(), sorted(chosen), strict=True):
            row = unpack(raw)
            j = max(blocks[g], key=lambda v: verify[v][a[1]])
            assert row == (j, ledger.at(j)[1], scores[g], verify[j][a[1]])
            assert hashlib.sha256(buf).hexdigest() == ref["fingerprints"][j]
            entries.append(row)
        if a == "CC":
            assert anchor.header[1:] == s.header[1:]
            assert [v[0][:3] for v in anchor.read()] == [r[:3] for r in entries]
        results[a] = dict(
            sha=reader.sha(path),
            admitted=admitted,
            copies=copies,
            cpu=cpu[a],
            entries=entries,
        )
    return k, dict(
        n=i + 1, groups=len(blocks), arms=results, total=time.process_time() - begin
    )


def origin(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    edge = ROOT / cfg["edge"]
    assert (
        reader.sha(edge / "design.json") == cfg["sha"]
        and reader.sha(edge / "records.json") == cfg["records"]
    )
    return edge, source(edge)


def run(root):
    edge, src = origin(root)
    prior = read(edge / "records.json")
    frozen = read(src / "gpu/frozen_hashes.json")
    cfg = src / "gpu/protocol.json"
    assert reader.sha(cfg) == frozen["protocol.json"]
    hashes = read(src / "gpu/shards/s0/hashes.json")
    jobs = [
        (root, edge, src, k, c, hashes[k], frozen["videos/" + k], prior[k])
        for k, c in read(cfg)["checks"].items()
    ]
    (root / "states").mkdir()
    rows = {}
    previous = root.with_name("online-twin-luma-20261214-r1") / "states"
    for k, ref in prior.items():
        if not (previous / (k + "_LL")).is_file():
            continue
        arms = {}
        for a in MODES:
            path = previous / (k + "_" + a)
            obj = Signal.restore(path.read_bytes())
            _, closed, n, g, admitted, copies, _ = obj.header
            assert obj.mode == a and closed and n == ref["n"]
            entries = []
            for raw, buf in obj.read():
                assert hashlib.sha256(buf).hexdigest() == ref["fingerprints"][raw[0]]
                entries.append(unpack(raw))
            assert len(entries) == 8
            arms[a] = dict(
                sha=reader.sha(path),
                admitted=admitted,
                copies=copies,
                cpu=None,
                entries=entries,
            )
            (root / "states" / path.name).symlink_to(path.resolve())
        rows[k] = dict(n=n, groups=g, arms=arms, total=None)
    assert len(rows) == 35
    jobs = [j for j in jobs if j[3] not in rows]
    with ProcessPoolExecutor(6) as pool:
        for k, v in pool.map(replay, jobs):
            rows[k] = v
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(rows), planned=len(prior)),
            )
    assert len(rows) == 284 and sum(r["n"] for r in rows.values()) == 62556
    write(root / "records.json", rows)
    costs = {
        a: {
            f: sum(r["arms"][a][f] or 0 for r in rows.values())
            for f in ["cpu", "copies", "admitted"]
        }
        for a in MODES
    }
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            sha=reader.sha(root / "records.json"),
            bytes=SIZE,
            groups=sum(r["groups"] for r in rows.values()),
            timed=len(jobs),
            cpu=sum(r["total"] or 0 for r in rows.values()),
            costs=costs,
        ),
    )
    print(costs)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
