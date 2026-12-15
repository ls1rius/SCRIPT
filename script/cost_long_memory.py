"""Observed retrieval cost per video and reader cost per question, without conflating stages."""

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.run_online_pilot import read, reader, write


def summarize(runs):
    totals = {}
    seen = set()
    for root in runs:
        if not read(root / "report.json")["complete"]:
            raise ValueError("unfinished batch")
        folder = root / "shards/s0"
        by_video = read(root / "queries.json")
        for key, qs in by_video.items():
            if key in seen:
                raise ValueError(key)
            seen.add(key)
            path = root / "states" / key
            meta = read(path / "metadata.json")
            outputs = [read(folder / f"{uid}.json") for uid in qs]
            for arm in outputs[0]:
                if arm not in ["top", "strat", "time", "novel", "nested"]:
                    continue
                if arm in ["top", "strat"]:
                    size = (path / "compressed.bin").stat().st_size
                    slug = key
                    frames = len(bank(path / "compressed.bin"))
                elif arm == "nested":
                    size = meta["nested"]["bytes"]
                    slug = key + ".nested"
                    frames = meta["nested"]["count"]
                else:
                    size = (path / (arm + ".bin")).stat().st_size
                    slug = key + "." + arm
                    frames = meta["counts"][arm]
                retrieval = read(folder / (slug + ".retrieval.json"))
                assert list(qs) == retrieval["uids"] and len(
                    retrieval["scores"]
                ) == len(qs)
                assert all(len(s) == frames for s in retrieval["scores"])
                entries = totals.setdefault(arm, [])
                entries.append(
                    {
                        "video": key,
                        "frames": frames,
                        "bytes": size,
                        "n": len(qs),
                        "read_and_clip_s": retrieval["read_and_clip_s"],
                        "reader_s": [
                            r[arm]["seconds"]
                            for r in outputs
                            if r[arm]["seconds"] is not None
                        ],
                        "tokens": [r[arm]["tokens"] for r in outputs],
                    }
                )

    def numbers(entries):
        seconds = [s for e in entries for s in e["reader_s"]]
        shared = sum(e["read_and_clip_s"] for e in entries)
        n = sum(e["n"] for e in entries)
        return {
            "videos": len(entries),
            "queries": n,
            "mean_bytes": statistics.mean(e["bytes"] for e in entries),
            "mean_frames": statistics.mean(e["frames"] for e in entries),
            "mean_total_tokens": statistics.mean(
                t for e in entries for t in e["tokens"]
            ),
            "retrieval_s_per_video": shared / len(entries),
            "retrieval_s_amortized": shared / n,
            "uncached_reader_calls": len(seconds),
            "reader_mean_s": statistics.mean(seconds) if seconds else None,
        }

    keys = {e["video"] for e in totals.get("nested", [])}
    return {
        "at": reader.now(),
        "all": {k: numbers(v) for k, v in totals.items()},
        "matched_nested": {
            k: numbers([r for r in v if r["video"] in keys]) for k, v in totals.items()
        }
        if keys
        else {},
        "warning": "Shared-device timing. top and strat share a single CLIP pass, which also includes loading the raw16 control. Frame/image embeddings reused only within the same video. Reader time excludes cached calls, loading JPEG, preprocessing before letters_of, and model setup. Timing excludes writing streams.",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, type=Path)
    s = ap.parse_args().series.resolve()
    value = summarize(sorted(p.parent for p in (s / "qa").glob("batch-*/report.json")))
    write(s / "costs.json", value)
    print(value["all"])
