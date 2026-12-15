"""Recover ordinal-linked fields, independently solve inverse roots, replay every ranking."""

from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_whiten import data, read, write, reader
from script_core.packet_key8 import ROOM, HEADER


def run(root):
    rep = read(root / "report.json")
    rows = {r["uid"]: r for r in rep["rows"]}
    n = 0
    ties = []
    for bank, k, ids, text, ref, iv in data(root):
        order = sorted((bank.images.info(j)[0], j) for j in range(152))
        stamps = []
        raw = []
        state = []
        keys = []
        for i, j in order:
            p = bank.images.payload(j)
            stamp = HEADER.unpack_from(p)[0]
            x = bank.at(i)
            assert stamp == x[0]
            stamps.append(stamp / 1000)
            raw.append(x[1:6])
            state.append(x[6:11])
            keys.append(np.frombuffer(p, np.int8, offset=ROOM))
        images = np.array(keys, np.float32)
        images /= np.sqrt((images**2).sum(1, keepdims=True))
        baseline = text @ images.T
        y = images.astype(float)
        y = y - np.average(y, axis=0)
        g = (y @ y.T) * (152 / (y * y).sum())
        for a, tags in [
            ("V", None),
            ("R", raw),
            ("S", state),
            ("X", state[76:] + state[:76]),
        ]:
            w = g.copy()
            if tags is not None:
                mult = np.zeros((152, 152))
                for field in zip(*tags):
                    f = np.array(field)
                    for label in set(field) - {0}:
                        mult += np.outer(f == label, f == label)
                np.fill_diagonal(mult, 5)
                w *= mult / 5
            u, s, v = np.linalg.svd(w + np.eye(152))
            rootmat = (u * np.sqrt(s)) @ v
            np.testing.assert_allclose(rootmat @ rootmat, w + np.eye(152), atol=1e-10)
            scores = np.linalg.solve(rootmat, y @ text.astype(float).T).T
            for uid, line, base in zip(ids, scores, baseline, strict=True):
                if uid not in rows:
                    continue
                r = rows[uid]
                lo, hi = iv[uid]
                rank = sorted(range(152), key=lambda i: -base[i])
                assert r["ids"]["U"] == rank[:16]
                for arm, top in [(a, 8), (a + "16", 0)]:
                    head = rank[:top]
                    tail = sorted(
                        (i for i in range(152) if i not in head), key=lambda i: -line[i]
                    )
                    ans = head + tail[: 16 - top]
                    expected = r["ids"][arm]
                    assert sorted(ans) == sorted(expected)
                    if ans != expected:
                        for i, j in zip(ans, expected, strict=True):
                            if i != j:
                                assert (
                                    np.array_equal(images[i], images[j])
                                    and abs(line[i] - line[j]) < 1e-12
                                )
                        ties.append([uid, arm])
                    assert sum(lo <= stamps[i] < hi for i in ans) == r["count"][arm]
                    n += 1
    assert n == 1089 * 8
    write(
        root / "verified.json",
        dict(sha=reader.sha(root / "report.json"), views=n, tied_order=ties),
    )
    print(n)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
