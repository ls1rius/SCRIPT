"""Two independent checks: interval replay and an endpoint counting certificate."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import reader, write
from script_core.key_envelope import audit
from script_core.online_retention import spread


def certificate(k, batch, gap):
    """Compute smallest allowance to guarantee no encoded image is lost before a query.

    At time t after full write-back at s, count m(t) current arrivals since s.
    Among these h(t) will survive to u=s+gap. For each forced batch all its
    contents survive iff ceil((m(t)-B)/batch)*batch <= h(t) for all t. Survivors
    have strictly better priority than any earlier arrival to be evicted.
    """
    step = 1
    while step * batch < gap:
        step *= 2
    stop = k * step
    sites = np.array([spread(t, k) for t in range(k, stop + gap)], dtype=np.int64)
    assert sites.shape == (stop + gap - k, k)
    best = 0
    witness = None
    for s in range(k, stop):
        z = sites[s - k + 1 : s - k + gap + 1]
        m = (z >= s).sum(axis=1)
        final = z[-1]
        h = np.searchsorted(final, np.arange(s + 1, s + gap + 1)) - np.searchsorted(
            final, s
        )
        bound = m - batch * (h // batch)
        i = int(np.argmax(bound))
        if int(bound[i]) > best:
            best = int(bound[i])
            witness = {
                "s": s,
                "t": s + 1 + i,
                "u": s + gap,
                "new_at_t": int(m[i]),
                "survive": int(h[i]),
                "new_at_u": int(m[-1]),
            }
    if best < batch:
        raise ValueError("insufficient horizon for the tail argument")
    return {
        "zero_loss_allowance": best,
        "bound_on_query": batch * ((best + batch - 1) // batch),
        "tail_starts": stop,
        "maximizer": witness,
    }


def lower_bound(s, t, u, k=192, batch=16):
    """At t, at most h + final padding slots of work can have been done cheaply."""
    new = set(spread(t, k)) - set(spread(s, k))
    final = set(spread(u, k)) - set(spread(s, k))
    h = len(new & final)
    padding = (-len(final)) % batch
    minimum = len(new) - (h + padding) // batch * batch
    return {
        "s": s,
        "t": t,
        "u": u,
        "new": len(new),
        "survive": h,
        "final": len(final),
        "padding": padding,
        "min_pending_limit": minimum,
        "min_query": batch * ((minimum + batch - 1) // batch),
    }


def run():
    cert = certificate(192, 16, 300)
    assert cert["zero_loss_allowance"] == 42
    lower = lower_bound(217, 292, 439)
    assert lower["min_query"] == cert["bound_on_query"] == 48
    witness = lower_bound(200, 322, 485)
    results = {str(v): audit(192, 16, v, 300) for v in (15, 16, 31, 32, 40, 41, 42, 48)}
    assert witness["min_pending_limit"] == 41
    assert (
        results["41"]["more_expensive"] == 0
        and results["41"]["max_wasted"]["waste"] > 0
    )
    assert (
        results["42"]["max_wasted"]["waste"]
        == results["48"]["max_wasted"]["waste"]
        == 0
    )
    assert results["32"]["first_failure"]["gap"] == 222
    return {
        "at": reader.now(),
        "certificate": cert,
        "lower_bound_48": lower,
        "lower_bound_41": witness,
        "replay": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    data = run()
    write(p.parse_args().out, data)
    print(data["certificate"], data["lower_bound_48"])
