"""Collapse duplicate video files only after comparing source IDs, intervals and bytes."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_nlq_overlap import DATA, NLQ, read, reader, write


def verify(root):
    summary = read(root / "report.json")
    assert not summary["overlap"] and not summary["nonstandard"]
    for f, digest in summary["sources"].items():
        assert reader.sha(Path(f)) == digest
    ids = read(DATA / "uid_to_ego4d.json")
    sha = {
        u: reader.sha(DATA / "videos" / (u + ".mp4")) for u in read(root / "media.json")
    }
    result = {}
    known = set()
    for sp, items in read(root / "matches.json").items():
        clips = {
            c["clip_uid"]: c
            for v in read(NLQ / f"nlq_{sp}.json")["videos"]
            for c in v["clips"]
        }
        unique = {}
        max_error = 0
        diffs = Counter()
        for r in items:
            u = r["clip"]
            v, a, i = r["id"].split("/")
            clip = clips[v]
            query = clip["annotations"][int(a)]["language_queries"][int(i)]
            meta = ids[u]
            assert (
                meta["starting_sec"] == r["start"]
                and meta["ending_sec"] == r["start"] + 180
            )
            assert (
                meta["video_uid"] == r["video"] and query["query"].strip() == r["query"]
            )
            for x in r["candidates"]:
                assert ids[x] == meta and sha[x] == sha[u]
            assert unique.setdefault(sha[u], u) == u
            assert 0 <= r["lo"] < r["hi"] <= 180
            for k, name in [("lo", "start"), ("hi", "end")]:
                reconstructed = (
                    clip["video_start_sec"]
                    + query["clip_" + name + "_sec"]
                    - r["start"]
                )
                dt = abs(reconstructed - r[k])
                max_error = max(max_error, dt)
                diffs[str(dt > 1 / 30)] += 1
        assert not set(unique).intersection(known)
        known.update(unique)
        result[sp] = {
            "distinct": len(unique),
            "max_clock_error_sec": max_error,
            "over_one_frame": diffs["True"],
        }
    write(root / "aliases.json", {"at": reader.now(), "results": result, "sha256": sha})
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args().out.resolve())
