"""Fixed-size signed vector codes for normalized similarity. No learned state."""

import numpy as np

from script_core.sealed_index import DIM


def layout(bits, mode):
    if bits not in (4, 6, 8) or mode not in ("max", "sqrt", "block", "mix"):
        raise ValueError("unknown vector format")
    return bits * DIM // 8 + (DIM // 64 * 2 if mode == "block" else 0)


def hadamard(x):
    a = x.copy()
    for i in range(8):
        v = a.reshape(-1, 2, 1 << i)
        left = v[:, 0, :].copy()
        v[:, 0, :] = left + v[:, 1, :]
        v[:, 1, :] = left - v[:, 1, :]
    return a / 16


SIGNS = np.random.default_rng(1213).choice(np.array([-1, 1], dtype=np.float32), DIM)


def pack(x, bits, mode):
    width = layout(bits, mode)
    x = np.asarray(x, dtype=np.float32)
    if (
        x.ndim != 2
        or x.shape[1] != DIM
        or not np.isfinite(x).all()
        or np.any(np.max(abs(x), 1) == 0)
    ):
        raise ValueError("invalid features")
    if mode == "mix":
        x = hadamard(x * SIGNS)
    v = x.reshape(len(x), -1, 64 if mode == "block" else DIM)
    scale = np.max(abs(v), axis=2, keepdims=True)
    unit = (v / np.where(scale > 0, scale, 1)).reshape(x.shape)
    if mode == "sqrt":
        unit = np.sign(unit) * np.sqrt(abs(unit))
    limit = (1 << (bits - 1)) - 1
    code = (np.rint(unit * limit).astype(np.int16) + limit).astype(np.uint8)
    binary = np.unpackbits(code[:, :, None], axis=2, bitorder="little")[:, :, :bits]
    payload = np.packbits(binary.reshape(len(x), -1), axis=1, bitorder="little")
    if mode == "block":
        values = scale.astype("<f2").reshape(len(x), -1)
        if not np.isfinite(values).all() or not np.all(np.max(values, axis=1) > 0):
            raise ValueError("out of scale range")
        payload = np.column_stack((payload, values.view(np.uint8)))
    assert payload.shape == (len(x), width)
    return payload


def unpack(storage, bits, mode):
    width = layout(bits, mode)
    if storage.dtype != np.uint8 or storage.ndim != 2 or storage.shape[1] != width:
        raise ValueError("invalid byte layout")
    part = bits * DIM // 8
    raw = np.unpackbits(storage[:, :part], axis=1, bitorder="little")
    code = np.packbits(raw.reshape(len(raw), DIM, bits), axis=2, bitorder="little")[
        :, :, 0
    ]
    limit = (1 << (bits - 1)) - 1
    if (code > 2 * limit).any():
        raise ValueError("reserved code")
    v = (code.astype(np.float32) - limit) / limit
    if mode == "sqrt":
        v *= abs(v)
    if mode == "mix":
        v = hadamard(v) * SIGNS
    if mode == "block":
        scale = storage[:, part:].copy().view("<f2")
        if not np.isfinite(scale).all() or (scale < 0).any():
            raise ValueError("invalid scale")
        v = (v.reshape(len(v), -1, 64) * scale[:, :, None]).reshape(len(v), DIM)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    if not (norm > 0).all():
        raise ValueError("zero vector")
    return v / norm
