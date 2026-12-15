"""Choose a W32 readout from this question's cached similarities alone."""

import math

import numpy as np


def features(scores):
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != (192,) or not np.isfinite(s).all():
        raise ValueError("expected 192 finite scores")
    old = s[:160]
    recent = (s[160:] - old.mean()) / max(1e-8, float(old.std()))
    top = np.argsort(-s, kind="stable")[:16]
    return [float(recent.mean()), float(recent.max()), float((top >= 160).mean())]


def probability(scores, params):
    z = float(np.dot(features(scores), params["weight"]) + params["bias"])
    return 1 / (1 + math.exp(-max(-700, z)))


def route(scores, params):
    return "uniform" if probability(scores, params) >= 0.5 else "W32"
