"""Serial continuation after the RGB allocation study. Do not tune on the transfer outcomes."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_memory_readout import ENTRY, read, reader, write


def continue_series(series, dev, confirm):
    cfg = read(series / "series.json")

    def status(state, **extra):
        write(
            series / "readout_status.json",
            {"at": reader.now(), "state": state, **extra},
        )

    def check():
        if (series / "STOP").exists():
            status("paused")
            raise SystemExit

    def run(out):
        check()
        if not (out / "report.json").exists():
            status("supervising", experiment=str(out))
            for cmd in ["supervise", "report"]:
                args = [
                    sys.executable,
                    str(out / "runtime" / ENTRY),
                    cmd,
                    "--out",
                    str(out),
                ]
                if cmd == "supervise":
                    args.extend(["--gpu", "02"])
                subprocess.run(args, check=True, cwd=ROOT)
        return read(out / "report.json")

    try:
        status("waiting_for_main_series", experiment=str(dev))
        while True:
            check()
            current = read(series / "status.json")
            if current["state"] == "complete":
                break
            if current["state"] in ("failed", "paused"):
                raise RuntimeError(current["state"])
            os.kill(current["pid"], 0)
            time.sleep(20)
        result = run(dev)
        write(series / "readout_dev.json", result)
        if not result["screen"]:
            status("complete", decision="no_transfer_below_screen", development=result)
            return
        check()
        if not confirm.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(dev / "runtime" / ENTRY),
                    "prepare",
                    "--out",
                    str(confirm),
                    "--source",
                    cfg["transfer"],
                ],
                check=True,
                cwd=ROOT,
            )
        test = run(confirm)
        write(series / "readout_transfer.json", test)
        status(
            "complete",
            decision="secondary_test_same_transfer_split",
            development=result,
            transfer=test,
        )
    except Exception as exc:
        status("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("series", "dev", "confirm"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    with (args.series / "readout.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        continue_series(
            args.series.resolve(), args.dev.resolve(), args.confirm.resolve()
        )
