"""Evaluate hit curves and paired controls for frozen recency allocations."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_bin_quota import DESIGN, read, reader, write
from script.report_reference_mask import contrast
from script_core.bin_quota import random_hit


def evaluate(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    assert reader.sha(root / "choices.jsonl") == read(root / "selection.json")["sha"]
    old = [
        r for r in read(ROOT / spec["locked"] / "report.json")["rows"] if r["w"] == 32
    ]
    labels = {
        r["uid"]: r
        for r in read(ROOT / read(ROOT / spec["banks"] / "design.json")["labels"])[
            "rows"
        ]
    }
    rows = []
    with (root / "choices.jsonl").open() as f:
        for line, prior in zip(f, old, strict=True):
            d = json.loads(line)
            meta = {k: d[k] for k in ["uid", "key", "stop", "group", "phase", "hash"]}
            assert all(prior[k] == v for k, v in meta.items())
            t = d["times"]
            ids = d["methods"]
            for name in ("global", "anchor", "suffix"):
                assert [t[i] for i in ids[name]] == prior["times"][name]
            assert [t[i] for i in d["curves"]["top"][8]] == prior["times"]["eight"]
            assert [t[i] for i in d["curves"]["top"][prior["recent"]]] == prior[
                "times"
            ]["locked"]
            lab = labels[d["uid"]]
            assert d["key"] == lab["key"] and not lab["clock"]
            lo, hi = lab["interval"]
            inside = {i for i, x in enumerate(t) if lo * 1000 <= x < hi * 1000}

            def hit(indices, inside=inside):
                return int(not inside.isdisjoint(indices))

            phase = prior["phase_name"]
            curves = {k: [hit(x) for x in seq] for k, seq in d["curves"].items()}
            curves["random"] = [
                random_hit(q, inside, hit([i for i in seq if i < 160]))
                for q, seq in enumerate(d["curves"]["top"])
            ]
            ids["locked"] = [t.index(v) for v in prior["times"]["locked"]]
            ok = {m: hit(ix) for m, ix in ids.items()}
            for m, v in ok.items():
                if m in prior["ok"]:
                    assert v == prior["ok"][m]
            tail = {m: sum(i >= 160 for i in ix) for m, ix in ids.items()}
            recent_hits = {m: hit([i for i in ix if i >= 160]) for m, ix in ids.items()}
            history = {m: hit([i for i in ix if i < 160]) for m, ix in ids.items()}
            assert history["adaptive"] == history["matched"]
            assert tail["adaptive"] == tail["matched"] >= tail["global"]
            if phase != "early":
                assert (
                    not any(recent_hits.values())
                    and ok["adaptive"] == ok["matched"] <= ok["global"]
                )
            delta = {m: len(set(ix) - set(ids["global"])) for m, ix in ids.items()}
            rows.append(
                {
                    **meta,
                    "delay": d["stop"] - hi,
                    "phase_name": phase,
                    "ok": ok,
                    "tail": tail,
                    "tail_hits": recent_hits,
                    "history": history,
                    "delta": delta,
                    "curves": curves,
                }
            )
    assert len(rows) == 1557
    return rows


def summarize(rows):
    def sums(field):
        return {m: sum(r[field][m] for r in rows) for m in rows[0][field]}

    tests = {
        m: contrast(rows, {"adaptive": 1, m: -1})
        for m in ("global", "matched", "mixed", "suffix", "midfill")
    }
    curves = {
        k: np.sum([r["curves"][k] for r in rows], axis=0).tolist()
        for k in rows[0]["curves"]
    }
    return {
        "n": len(rows),
        "videos": len({r["key"] for r in rows}),
        "questions": len({r["uid"] for r in rows}),
        "totals": sums("ok"),
        "history": sums("history"),
        "recent": sums("tail_hits"),
        "tail_count": sums("tail"),
        "changes": sums("delta"),
        "curves": curves,
        "tests": tests,
    }


def report(root):
    rows = evaluate(root)
    stats = {}
    for g in ("jitter", "fixed"):
        group = [r for r in rows if (r["group"] == "jitter") == (g == "jitter")]
        assert len(group) == (843 if g == "jitter" else 714)
        parts = {"all": group}
        for phase in ("early", "middle", "late"):
            parts[phase] = [r for r in group if r["phase_name"] == phase]
        if g == "jitter":
            for lag in range(0, 32, 8):
                parts[str(lag)] = [r for r in group if lag <= r["delay"] < lag + 8]
        stats[g] = {k: summarize(s) for k, s in parts.items()}
        for k, d in stats[g].items():
            print(
                g,
                k,
                d["n"],
                list(d["totals"].values()),
                "vs global, matched",
                [
                    (
                        d["tests"][m]["net"],
                        np.round(d["tests"][m]["ci_pp"], 2).tolist(),
                        round(d["tests"][m]["video_sign_flip_p"], 6),
                    )
                    for m in ("global", "matched")
                ],
            )

    def passed(m):
        return all(
            c["all"]["tests"][m]["ci_pp"][0] > 0
            and c["all"]["tests"][m]["video_sign_flip_p"] < 0.05
            for c in stats.values()
        )

    main = passed("global")
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "primary": main,
            "specific": main and passed("matched"),
            "stats": stats,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out)
