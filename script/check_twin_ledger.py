"""Recompute temporal clause alignment by forward scanning; verify joint scores."""

import sys, re, itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_ledger import (
    metadata,
    read,
    write,
    reader,
    split,
    Ledger,
    spread,
)
from script.audit_twin_scale import paired


def independent(q, vec, codes):
    sentences = split(q)
    phrases = sorted(set(sum(sentences, [])))
    evidence = np.stack([vec[v] for v in phrases])
    sims = codes @ evidence.T
    sims -= sims.mean(axis=1, keepdims=True)
    k = max(map(len, sentences))
    if k == 1:
        words = set(re.findall("[a-z]+", q["question"].lower()))
        end = (
            bool(words & {"after", "later"})
            if q["task"] == "EOR"
            else not words & {"start", "beginning"}
        )
        m = (len(codes) + 2) // 3
        scores = (sims[-m:] if end else sims[:m]).mean(axis=0)
        return [scores[phrases.index(p[0])] for p in sentences]
    if k > len(codes):
        return [0] * len(sentences)
    out = []
    for seq in sentences:
        dp = [0] + [-np.inf] * len(seq)
        ix = [phrases.index(v) for v in seq]
        for line in sims:
            for j in reversed(range(len(seq))):
                dp[j + 1] = max(dp[j + 1], dp[j] + line[ix[j]])
        out.append(dp[-1] / len(seq))
    return out


def verify(root):
    report = read(root / "report.json")
    meta = metadata(root)
    with np.load(root / "text.npz") as z:
        vec = dict(zip(z["phrases"].tolist(), z["features"], strict=True))
    count = 0
    diffs = []
    stems = []
    for row in report["rows"]:
        u = row["uid"]
        q = meta[u]
        winners = {}
        for b, label in enumerate("AB"):
            s = Ledger(
                (root / "gpu/shards/s0" / (u + "_" + label + ".bin")).read_bytes()
            )
            n = (s.n + 1) // 2
            x = np.array(
                [
                    [
                        1.0 if val & (128 >> j) else -1.0
                        for val in s.at(i)[-1]
                        for j in range(8)
                    ]
                    for i in range(n)
                ]
            )
            ids = list(range(n))
            change = [i for i in ids if not i or s.at(i - 1)[3] != s.at(i)[3]]
            for arm, seq in dict(
                full=ids,
                reverse=ids[::-1],
                live=[i for i in spread(s.n, 8) if i < n],
                fourth=ids[::4],
                change=change,
            ).items():
                raw = independent(q, vec, x[seq])
                assert np.allclose(raw, row[arm]["raw"][b], rtol=0, atol=1e-8)
                winners.setdefault(arm, []).append(
                    set(np.flatnonzero(raw == np.max(raw)))
                )
                count += 1
        answers = ["ABCDEF".index(q["answer_" + v]) for v in "ab"]
        for arm, tops in winners.items():
            score = (
                sum(
                    all(
                        next(i for i in order if i in t) == a
                        for t, a in zip(tops, answers)
                    )
                    for order in itertools.permutations(range(6))
                )
                / 720
            )
            assert abs(score - row[arm]["common_rule"]) < 1e-9
        if q["task"] == "EOR":
            diffs.append(row["full"]["common_rule"] - row["reverse"]["common_rule"])
            stems.append(row["stem"])
    assert count == 1420 and len(diffs) == 65
    assert paired(stems, diffs) == report["stats"]["EOR"]["tests"]["reverse"]
    write(
        root / "checked.json",
        dict(
            at=reader.now(),
            complete=True,
            scores=count,
            pairs=len(meta),
            report=reader.sha(root / "report.json"),
        ),
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
