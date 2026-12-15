"""Fixed-rate search keys. The writer still observes uncompressed inputs."""

import numpy as np

BITS = dict(D=8, Q=4, H=4, T=2, S=1)
SIGNS = np.random.default_rng(1214).choice([-1.0, 1.0], size=768).astype(np.float32)
SIGNS.flags.writeable = False


def unit(x):
    v = x.astype(np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("invalid key")
    return v / norm


def rotate(x):
    if x.shape[-1] != 768:
        raise ValueError("dimensions")
    y = np.ascontiguousarray(x * SIGNS)
    for k in range(8):
        z = y.reshape(-1, 2, 2**k)
        left = z[:, 0].copy()
        z[:, 0] += z[:, 1]
        z[:, 1] = left - z[:, 1]
    return y / 16


def encode(key, mode):
    if key.dtype != np.int8 or key.shape[-1] != 768:
        raise ValueError("expected signed bytes")
    x = unit(key)
    if mode == "D":
        return key.tobytes()
    if mode == "S":
        return np.packbits(key >= 0, axis=-1, bitorder="little").tobytes()
    if mode == "H":
        x = rotate(x)
    if mode == "T":
        code = np.digitize(x * np.float32(768**0.5), [-1, 0, 1])
    elif mode in ["H", "Q"]:
        code = np.rint(x * np.float32(2.5 * 768**0.5)).clip(-7, 7) + 7
    else:
        raise ValueError("mode")
    bits = BITS[mode]
    stride = 8 // bits
    blocks = code.astype(np.uint8).reshape(-1, stride)
    return np.bitwise_or.reduce(
        blocks << (np.arange(stride, dtype=np.uint8) * bits), axis=1
    ).tobytes()


def decode(buf, mode):
    bits = BITS[mode]
    if not len(buf) or len(buf) % (96 * bits):
        raise ValueError("length")
    if mode == "D":
        return unit(np.frombuffer(buf, np.int8).reshape(-1, 768))
    shifts = np.arange(0, 8, bits, dtype=np.uint8)
    col = np.frombuffer(buf, np.uint8)[:, None]
    raw = ((col >> shifts) & ((1 << bits) - 1)).reshape(-1, 768)
    if bits == 4 and raw.max() > 14:
        raise ValueError("reserved code")
    return unit(raw.astype(np.float32) - {4: 7, 2: 1.5, 1: 0.5}[bits])
