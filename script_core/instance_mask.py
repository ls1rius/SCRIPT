"""Equal-area template regions and integer-moment masked normalized correlation."""

import numpy as np
from scipy.fft import rfft2, irfft2, next_fast_len


def masks(h, w):
    y, x = np.indices((h, w))
    distance = np.maximum(abs(2 * x + 1 - w) * h, abs(2 * y + 1 - h) * w)
    order = np.argsort(distance.ravel(), kind="stable")
    n = len(order) // 2
    if not n:
        raise ValueError("need two pixels")
    indices = np.empty_like(order)
    indices[order] = np.arange(len(order))
    indices = indices.reshape(h, w)
    return {
        "inner": indices < n,
        "outer": indices >= len(order) - n,
        "full": indices >= 0,
    }


def prepare(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("uint8 rgb")
    x = rgb.transpose(2, 0, 1).astype(float)
    shape = tuple(next_fast_len(n, real=True) for n in x.shape[1:])
    return rgb.shape[:2], shape, rfft2(x, s=shape), rfft2((x * x).sum(0), s=shape)


def scores(prepared, templates, mask):
    """Return one valid score map per template. Circular wrap is outside valid offsets."""
    (H, W), shape, fx, fx2 = prepared
    h, w = mask.shape
    assert h <= H and w <= W and mask.dtype == bool and mask.any()
    n = int(mask.sum())

    def corr(spec):
        a = irfft2(spec, s=shape)[..., : H - h + 1, : W - w + 1]
        rounded = a.round()
        assert abs(a - rounded).max() < 0.01
        return rounded

    fm = rfft2(mask.astype(float), s=shape).conj()
    sx = corr(fx * fm)
    vx = n * corr(fx2 * fm) - (sx * sx).sum(0)
    assert vx.min() >= 0
    result = []
    for template in templates:
        assert template.shape == (h, w, 3) and template.dtype == np.uint8
        t = template.transpose(2, 0, 1).astype(float) * mask
        st = t.sum((1, 2))
        vt = n * (t * t).sum() - st @ st
        xy = corr((fx * rfft2(t, s=shape).conj()).sum(0))
        num = n * xy - (sx * st[:, None, None]).sum(0)
        den = np.sqrt(vx * vt)
        z = np.divide(num, den, where=den > 0, out=np.full_like(num, -np.inf))
        assert np.max(abs(z[np.isfinite(z)]), initial=0) <= 1 + 1e-10
        result.append(z)
    return result
