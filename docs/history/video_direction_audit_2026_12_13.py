"""Exploratory reanalysis of existing SCRIPT results. Run from the project root (vts, CPU)."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def audit_scores():
    work = Path(__file__).resolve().parents[2] / "workdirs"
    base = work / "reader-32b-plus-500-20261128-r1"
    split = json.loads((base / "cohorts.json").read_text())
    ids = split["dev"] + split["rest"]
    labels = json.loads((base / "evaluation_only.json").read_text())
    y = np.array([labels[i] for i in ids])
    mapping = json.loads(
        (work.parent / "data/EgoSchema/egoschema/uid_to_ego4d.json").read_text()
    )
    source = np.array([mapping[i]["video_uid"] for i in ids])
    start = np.array([mapping[i]["starting_sec"] for i in ids])
    assert all(
        mapping[i]["ending_sec"] - mapping[i]["starting_sec"] == 180 for i in ids
    )
    dev = np.arange(len(y)) < 300
    rest = ~dev
    shared = rest & np.isin(source, source[dev])
    disjoint = rest & ~shared
    delta = [
        min(abs(start[dev & (source == source[i])] - start[i]))
        for i in np.where(shared)[0]
    ]
    print(
        "sources, clips, shared sources, Rest from shared, identical clips, partially overlapping",
        len(set(source)),
        len(set(zip(source, start))),
        len(set(source[shared])),
        len(delta),
        delta.count(0),
        sum(0 < x < 180 for x in delta),
    )

    def read(pattern, names):
        records = {}
        for path in sorted(work.glob(pattern + "/shards/*/runs/*/scores.json")):
            row = json.loads(path.read_text())
            key = row["question_id"]
            assert row["complete"] and key not in records and key == path.parent.name
            records[key] = [row[k]["normalized"] for k in names.split()]
        assert set(records) == set(ids)
        return np.array([records[i] for i in ids])

    anchor = "qonly+F_h364"
    a = read(base.name, anchor + " qonly+F qonly+F32 full+F full+F32 full+F_h364")
    v = read(
        "caption-verify-32b-500-20261129-r2", "ver40+F_h364 ver60+F_h364 full+F_h364"
    )
    notes = read("observe-answer-32b-500-20261129-r1", "notes_q+F " + anchor)
    pool = read("caption-pool-32b-500-20261130-r3", "pool_la_ver108+F_h364")
    human = read("reader-narration-32b-500-20261128-r?", "human " + anchor)
    assert np.allclose(a[:, 0], human[:, 1]) and np.allclose(a[:, 0], notes[:, 1])
    assert np.allclose(a[:, -1], v[:, -1])
    logp = np.concatenate([a, v[:, :2], notes[:, :1], pool], axis=1)
    p = np.exp(logp)
    assert np.allclose(p.sum(axis=2), 1)
    pred = p.argmax(axis=2)
    hit = pred == y[:, None]
    ref = hit[:, 0]
    h = human[:, 0].argmax(axis=1) == y
    votes = np.eye(5)[pred].sum(axis=1)
    # Break vote ties by the anchor when possible, then the earliest letter.
    majority = (votes + 0.1 * np.eye(5)[pred[:, 0]]).argmax(axis=1)
    print("inputs: full, rest correct", hit.sum(axis=0), hit[rest].sum(axis=0))
    print(
        "split size, anchor, human, human gains/losses, all correct, none correct, same wrong, human rescues none"
    )
    for name, mask in [
        ("all", dev | rest),
        ("dev", dev),
        ("rest", rest),
        ("rest_disjoint", disjoint),
    ]:
        none = mask & ~hit.any(axis=1)
        print(
            name,
            mask.sum(),
            ref[mask].sum(),
            h[mask].sum(),
            (mask & h & ~ref).sum(),
            (mask & ~h & ref).sum(),
            hit[mask].all(axis=1).sum(),
            none.sum(),
            (none & (votes.max(axis=1) == 10)).sum(),
            (none & h).sum(),
        )

    # Option-level logistic scoring. Same coefficients for A-E, no question ID or gold-answer features.
    # Each option receives 10 probabilities, 10 winner flags and its vote fraction.
    X = np.concatenate([p, np.eye(5)[pred], votes[:, None, :] / 10], axis=1).transpose(
        0, 2, 1
    )
    target = np.eye(5, dtype=int)[y]

    def choose(train, test):
        model = LogisticRegression(C=1, solver="lbfgs", max_iter=1000)
        model.fit(X[train].reshape(-1, X.shape[-1]), target[train].ravel())
        scores = model.decision_function(X[test].reshape(-1, X.shape[-1])).reshape(
            -1, 5
        )
        return np.where(votes[test] > 0, scores, -np.inf).argmax(axis=1)

    oof = np.full(len(y), -1)
    for train, test in GroupKFold(n_splits=5).split(X, y, groups=source):
        assert set(source[train]).isdisjoint(source[test])
        oof[test] = choose(train, test)
    assert (oof >= 0).all()
    routed = pred[:, 0].copy()
    routed[rest] = choose(dev, rest)
    print("method, correct, gains, losses")

    def compare(name, dec, mask):
        good = dec == y
        print(
            name,
            good[mask].sum(),
            (mask & good & ~ref).sum(),
            (mask & ~good & ref).sum(),
        )

    compare("Dev->Rest", routed, rest)
    compare("Dev->Rest_disjoint", routed, disjoint)
    for name, dec in [
        ("anchor", pred[:, 0]),
        ("vote", majority),
        ("avg", p.mean(axis=1).argmax(axis=1)),
        ("most_confident", pred[np.arange(len(y)), p.max(axis=2).argmax(axis=1)]),
        ("group5", oof),
    ]:
        compare(name, dec, dev | rest)
        compare(name + "_rest", dec, rest)
    print(
        "anchor vote count range, n, anchor correct, human correct, human gains, oracle, group5 correct"
    )
    for lo, hi in [(1, 5), (6, 9), (10, 10)]:
        count = votes[np.arange(len(y)), pred[:, 0]]
        mask = (lo <= count) & (count <= hi)
        print(
            lo,
            hi,
            mask.sum(),
            ref[mask].sum(),
            h[mask].sum(),
            (h & ~ref & mask).sum(),
            hit[mask].any(axis=1).sum(),
            (oof[mask] == y[mask]).sum(),
        )

    # Bootstrap fixed out-of-fold predictions by source. Does not include refitting variability.
    _, group = np.unique(source, return_inverse=True)
    sizes = np.bincount(group)
    diff = np.bincount(group, weights=(oof == y).astype(int) - ref)
    draw = np.random.default_rng(1213).integers(0, len(sizes), size=(10000, len(sizes)))
    print(
        "group5 change vs anchor, bootstrap percentile interval in pp",
        np.percentile(100 * diff[draw].sum(1) / sizes[draw].sum(1), [2.5, 97.5]),
    )

    # For a fixed text source: text-only and frame-only readers disagree on correctness.
    # How often does joint input keep the unique correct side?
    for method, txt, both in [
        (
            "notes",
            read("observe-answer-32b-500-20261129-r1", "notes_q_only")[:, 0],
            notes[:, 0],
        ),
        (
            "human",
            human[:, 0],
            read("reader-narration-32b-500-20261128-r?", "human+F_h364")[:, 0],
        ),
        ("lavila", read("caption-verify-32b-500-20261129-r2", "full")[:, 0], a[:, -1]),
        (
            "pool",
            read("caption-pool-32b-500-20261130-r3", "pool_la_ver108")[:, 0],
            pool[:, 0],
        ),
    ]:
        t, b = txt.argmax(axis=1) == y, both.argmax(axis=1) == y
        print(method, "text and joint correct", t.sum(), b.sum())
        for code, mask in [
            ("text_only", t & ~ref),
            ("vision_only", ref & ~t),
            ("both", ref & t),
            ("neither", ~ref & ~t),
        ]:
            print(
                code,
                mask.sum(),
                b[mask].sum(),
                "joint equals vision",
                (both[mask].argmax(1) == pred[mask, 0]).sum(),
            )


def twinpast_coverage(path):
    """Coverage of continuous-time grids, independent of model and decoder."""
    import hashlib

    raw = Path(path).read_bytes()
    print("TwinPast metadata SHA256", hashlib.sha256(raw).hexdigest())
    rows = [json.loads(line) for line in raw.splitlines()]
    valid = [r for r in rows if r["evidence_intervals"]]
    print(
        "pairs, annotated, same answers",
        len(rows),
        len(valid),
        sum(r["answer_a"] == r["answer_b"] for r in rows),
    )

    def intervals(r):
        return r["evidence_intervals"]["A"] + r["evidence_intervals"]["B"]

    invalid = [
        r["pair_id"]
        for r in valid
        if not all(0 <= s < t <= r["t_query"] for s, t in intervals(r))
    ]
    print("outside query prefix or invalid", invalid)
    valid = [r for r in valid if r["pair_id"] not in invalid]
    print(
        "median query time, pairs with all annotated intervals in first half",
        np.median([r["t_query"] for r in valid]),
        sum(max(t for s, t in intervals(r)) <= r["t_query"] / 2 for r in valid),
    )
    for tag, subset in [
        ("all", valid),
        ("single", [r for r in valid if len(intervals(r)) == 2]),
        ("multi", [r for r in valid if len(intervals(r)) > 2]),
    ]:
        print(tag, len(subset))
        for mode in (
            "U16",
            "U32",
            "U64",
            "1fps",
            "2fps",
            "4fps",
            "grid16",
            "grid32",
            "early16",
            "early32",
        ):
            counts = []
            for r in subset:
                T = r["t_query"]
                if mode.startswith("U"):
                    n = int(mode[1:])
                    times = (np.arange(n) + 0.5) * T / n
                elif mode.startswith(("grid", "early")):
                    # Diagnostic reference at query time. Early sampling gives up the second half.
                    grid = np.arange(0.0, T, 0.25)
                    if mode.startswith("early"):
                        grid = grid[grid < T / 2]
                    n = min(int(mode[-2:]), len(grid))
                    times = grid[((np.arange(n) + 0.5) * len(grid) / n).astype(int)]
                else:
                    fps = int(mode[0])
                    times = np.arange(0.0, T, 1.0 / fps)
                counts.append(
                    min(
                        np.count_nonzero((times >= s) & (times < t))
                        for s, t in intervals(r)
                    )
                )
            print(
                mode,
                "all spans >=1 / >=2",
                sum(c >= 1 for c in counts),
                sum(c >= 2 for c in counts),
            )


if __name__ == "__main__":
    audit_scores()
    if len(sys.argv) > 1:
        twinpast_coverage(sys.argv[1])
