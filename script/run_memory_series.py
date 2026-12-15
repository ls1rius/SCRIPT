"""Run frozen studies sequentially, select a single method and test it on fresh pairs."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_memory_study import prepare, read, reader, write

CANDIDATES = {
    "low48": "resolution",
    "mixed32": "resolution",
    "detail": "detail",
    "low32": "detail",
}


def choose(results):
    counts = {
        arm: results[stage]["metrics"][arm]["pairs"]
        for arm, stage in CANDIDATES.items()
    }
    best = max(counts, key=counts.get)
    base = results["resolution"]["metrics"]["spread16"]["pairs"]
    return {
        "dev_correct": counts,
        "base": base,
        "winner": best,
        "screen_passed": counts[best] - base >= 5,
    }


def run(series):
    config = read(series / "series.json")

    def status(state, **other):
        write(
            series / "status.json",
            {"at": reader.now(), "state": state, "pid": os.getpid(), **other},
        )

    def stop_check():
        if (series / "STOP").exists():
            status("paused")
            raise SystemExit(0)

    def invoke(stage, out, cmd):
        entry = out / "runtime/script/run_memory_study.py"
        with (series / f"{stage}_{cmd}.log").open("a") as log:
            args = [sys.executable, str(entry), cmd, "--out", str(out)]
            if cmd == "supervise":
                args += ["--gpu", "02"]
            subprocess.run(
                args, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )

    def evaluate(stage, out):
        stop_check()
        control = out / "control/queue_status.json"
        report = out / "report.json"
        if not (out / "control").exists():
            status("supervising", stage=stage, experiment=str(out))
            invoke(stage, out, "supervise")
        while not report.exists():
            stop_check()
            state = read(control)
            if state["state"] == "failed":
                raise RuntimeError(state)
            if state["state"] == "complete":
                if stage == "events":
                    # The first experiment has its own attached reporter.
                    time.sleep(5)
                    if not report.exists():
                        raise RuntimeError("See events report.log")
                else:
                    invoke(stage, out, "report")
                break
            os.kill(state["controller_pid"], 0)
            status("observing", stage=stage, experiment=str(out))
            time.sleep(10)
        result = read(report)
        if not result["complete"] or read(control)["state"] != "complete":
            raise RuntimeError("Inconsistent completion")
        write(series / f"{stage}.json", result)
        return result

    try:
        results = {}
        for stage in ["events", "resolution", "detail"]:
            results[stage] = evaluate(stage, Path(config[stage]))
        decision = choose(results)
        write(series / "decision.json", decision)
        data = Path(config["data"])
        status("checking_transfer_data", decision=decision)
        while not (data / "frozen_hashes.json").exists():
            stop_check()
            if subprocess.run(
                ["tmux", "has-session", "-t", config["data_session"]],
                capture_output=True,
                check=False,
            ).returncode:
                if (data / "frozen_hashes.json").exists():
                    break
                raise RuntimeError("Transfer data incomplete; inspect data.log")
            time.sleep(10)
        stop_check()
        target = Path(config["transfer"])
        if not target.exists():
            status("preparing_transfer", decision=decision)
            prepare(target, data, "confirm_" + decision["winner"])
        assert (
            read(target / "protocol.json")["method"] == "confirm_" + decision["winner"]
        )
        result = evaluate("transfer", target)
        primary = result["comparisons"][0]
        confirmed = primary["net"] > 0 and primary["p"] < 0.05
        summary = {
            "at": reader.now(),
            "dev_selection": decision,
            "transfer_primary": primary,
            "confirmed": confirmed,
            "next": "validate_on_long_video"
            if confirmed
            else "isolate_temporal_readout",
        }
        write(series / "conclusion.json", summary)
        status("complete", summary=summary)
    except Exception:
        status("failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", required=True, type=Path)
    root = p.parse_args().series.resolve()
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root)
