"""Evaluate time-directed option alignment only on closed TwinPast ledgers."""

from pathlib import Path
import sys, re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_ledger import (
    metadata,
    read,
    write,
    reader,
    Ledger,
    CLIP,
    DESIGN,
    SIZE,
    spread,
)
from script_core.twin_ledger import CAP, EMPTY
from script.audit_twin_ties import normalized, metrics
from script.audit_twin_scale import paired


def split(q):
    groups = []
    for option in q["options"]:
        text = option.strip().lower().rstrip(".")
        parts = (
            re.split(r"\s*→\s*|,\s*(?:then|followed by|before)\s+", text)
            if q["task"] == "EOR"
            else [text]
        )
        assert all(parts)
        groups.append(parts)
    return groups


def prepare_text(root):
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    meta = metadata(root)
    phrases = sorted({s for q in meta.values() for parts in split(q) for s in parts})
    tok = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
    model = CLIPTextModelWithProjection.from_pretrained(
        CLIP, local_files_only=True
    ).eval()
    features = []
    with torch.inference_mode():
        for i in range(0, len(phrases), 32):
            z = tok(
                phrases[i : i + 32],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            features.extend(
                torch.nn.functional.normalize(model(**z).text_embeds.float()).numpy()
            )
    np.savez(root / "text.npz", phrases=phrases, features=features)
    print("clauses", len(phrases), flush=True)


def ordered(x):
    if x.ndim != 2 or len(x) < x.shape[1] or not x.shape[1]:
        raise ValueError("alignment size")
    best = x[:, 0].copy()
    for j in range(1, x.shape[1]):
        best = np.maximum.accumulate(best)[:-1] + x[j:, j]
    return float(best.max() / x.shape[1])


def score(q, features, x):
    groups = split(q)
    unique = sorted(set(sum(groups, [])))
    logits = x @ np.array([features[s] for s in unique]).T
    logits -= logits.mean(axis=1, keepdims=True)
    if max(map(len, groups)) == 1:
        question = q["question"].lower()
        last = (
            bool(re.search(r"\b(later|after)\b", question))
            if q["task"] == "EOR"
            else not re.search(r"\b(start|beginning)\b", question)
        )
        width = (len(x) + 2) // 3
        logits = logits[-width:] if last else logits[:width]
        return [float(logits[:, unique.index(parts[0])].mean()) for parts in groups]
    if max(map(len, groups)) > len(x):
        return [0.0] * len(groups)
    return [ordered(logits[:, [unique.index(s) for s in parts]]) for parts in groups]


def examine(state):
    assert 8 <= state.n <= CAP and len(state.data) == SIZE
    slots = dict(state.slots())
    assert list(slots) == spread(state.n, 8)
    labels = []
    codes = []
    last = -1
    prev = EMPTY
    for i in range(state.n):
        _, t, p, a, raw = state.at(i)
        if i and labels[-1] != a:
            prev = i - 1
        assert last < t and p == prev and 0 <= a <= 32
        if i in slots:
            assert t == slots[i]
        last = t
        codes.append(raw)
        labels.append(a)
    half = list(range((state.n + 1) // 2))
    x = (
        np.unpackbits(
            np.frombuffer(b"".join(codes), dtype=np.uint8).reshape(state.n, 96), axis=1
        ).astype(float)
        * 2
        - 1
    )
    arms = dict(
        full=half,
        reverse=half[::-1],
        live=[i for i in half if i in slots],
        fourth=half[::4],
        change=[i for i in half if i == 0 or labels[i - 1] != labels[i]],
    )
    return {k: x[v] for k, v in arms.items()}


def summarize(rows):
    stems = [r["stem"] for r in rows]
    totals = {}
    for a in ["full", "reverse", "live", "fourth", "change"]:
        totals[a] = {
            k: sum(r[a][k] for r in rows)
            for k in ["common_rule", "tie", "assignment", "branch", "reads"]
        }
    tests = {
        a: paired(stems, [r["full"]["common_rule"] - r[a]["common_rule"] for r in rows])
        for a in totals
        if a != "full"
    }
    return dict(n=len(rows), stems=len(set(stems)), totals=totals, tests=tests)


def run(root):
    meta = metadata(root)
    d = root / "gpu"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    out = d / "shards/s0"
    hashes = read(out / "hashes.json")
    assert len(hashes) == 284 and read(out / "progress.json")["arrivals"] == 62556
    with np.load(root / "text.npz") as z:
        features = dict(zip(z["phrases"].tolist(), z["features"], strict=True))
    rows = []
    for u, q in meta.items():
        row = dict(uid=u, stem=normalized(q), task=q["task"])
        results = []
        for branch in "AB":
            k = u + "_" + branch
            p = out / (k + ".bin")
            assert reader.sha(p) == hashes[k]
            state = Ledger(p.read_bytes())
            assert state.at(state.n - 1)[1] < q["t_query"]
            arms = examine(state)
            results.append(
                {a: (score(q, features, x), len(x)) for a, x in arms.items()}
            )
        y, z = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        for arm in arms:
            (a, n), (b, m) = [r[arm] for r in results]
            result, _ = metrics(a, b, y, z)
            result["branch"] = sum(
                int(s[g] == max(s)) / s.count(max(s)) for s, g in [(a, y), (b, z)]
            )
            row[arm] = dict(result, reads=n + m, raw=[a, b])
        rows.append(row)
    stats = {
        task: summarize([r for r in rows if r["task"] == task])
        for task in ["EOR", "HSR"]
    }
    primary = stats["EOR"]["tests"]["reverse"]
    passed = primary["ci95"][0] > 0 and primary["sign_p"] < 0.05
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            design=DESIGN,
            bytes=SIZE,
            stats=stats,
            rows=rows,
        ),
    )
    print(passed, stats)


if __name__ == "__main__":
    root = Path(sys.argv[2]).resolve()
    {"text": prepare_text, "report": run}[sys.argv[1]](root)
