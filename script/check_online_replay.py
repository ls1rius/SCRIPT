"""Compare the real bounded RGB buffer to the pilot's causal index replay."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core.online_retention import OnlineFrameBank


def check(root):
    cases = json.loads((root / "cases.json").read_text())
    manifest = {}
    counts = 0
    for uid, item in cases.items():
        path = root / "frames" / f"{uid}.npy"
        banks = {k: OnlineFrameBank(k) for k in (16, 32)}
        # Stream the .npy file sequentially. Re-open only for the independent comparison.
        with path.open("rb") as f:
            assert np.lib.format.read_magic(f) == (1, 0)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            assert (
                not fortran
                and shape == (len(item["times"]), 196, 336, 3)
                and dtype == np.uint8
            )
            for t in item["times"]:
                payload = np.frombuffer(f.read(196 * 336 * 3), dtype=dtype).reshape(
                    shape[1:]
                )
                for bank in banks.values():
                    bank.push(t, payload)
                counts += 1
            assert not f.read(1)
        expected = np.load(path, mmap_mode="r")
        manifest[uid] = {}
        for k, bank in banks.items():
            digest = hashlib.sha256()
            idx = []
            for i, t, img in bank.observations():
                assert t == item["times"][i] and np.array_equal(img, expected[i])
                idx.append(i)
                digest.update(img)
            assert idx == item["arms"][f"spread{k}"]
            manifest[uid][k] = digest.hexdigest()
    result = {
        "branches": len(cases),
        "arrivals": counts,
        "rgb_bytes": {k: b.frames.nbytes for k, b in banks.items()},
        "sha256": manifest,
    }
    (root / "replay_check.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "sha256"})


if __name__ == "__main__":
    check(Path(sys.argv[1]))
