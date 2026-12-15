"""CPU-only follow-up. Do not examine the held-out questions piecemeal."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write


def follow(series, curve, study, rank):
    def stage(name):
        write(
            study / "status.json",
            {"at": reader.now(), "pid": os.getpid(), "state": name},
        )

    def wait(path, field, monitor=None):
        stage("waiting_for_" + path.stem)
        while True:
            if any((d / "STOP").exists() for d in (series, curve, study, rank)):
                raise RuntimeError("stopped")
            if path.exists():
                data = read(path)
                if field == "missing":
                    if data[field]:
                        raise ValueError(data)
                    return
                if data[field] == "complete":
                    return
                if data[field] in ("failed", "missing_data"):
                    raise RuntimeError(data)
            if monitor and path.exists():
                try:
                    os.kill(data[monitor], 0)
                except ProcessLookupError:
                    if read(path)[field] != "complete":
                        raise
                    return
            time.sleep(25)

    def run(script, *args):
        stage(script + "_" + str(args[-1]))
        subprocess.run(
            [
                sys.executable,
                ROOT / "script" / ("audit_" + script + ".py"),
                "--series",
                series,
                *args,
            ],
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        )

    def age(part):
        run("evidence_age", "--curve", curve, "--study", study, "--part", part)

    try:
        wait(series / "packing.json", "missing")
        age("storage")
        wait(series / "long_status.json", "status", "controller")
        for script, filename in [
            ("rank_dilution", "test_ranks.json"),
            ("rank_competition", "test.json"),
        ]:
            run(script, "--out", rank / filename, "--part", "test")
        wait(curve / "status.json", "state", "pid")
        age("test")
        stage("complete")
    except Exception:
        stage("failed")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ["series", "curve", "study", "rank"]:
        parser.add_argument("--" + field, type=Path, required=True)
    follow(**vars(parser.parse_args()))
