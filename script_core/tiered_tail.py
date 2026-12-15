"""Recent slots at powers-of-two time scales, addressable by prefix count."""

from script_core.eager_tail import EagerTail
from script_core.online_retention import spread


def tiered(n, levels=(8, 8, 16), capacity=192):
    if n < 0 or not levels or min(levels) <= 0 or sum(levels) >= capacity:
        raise ValueError("invalid prefix or tiers")
    k = capacity - levels[0]
    m = max(0, n - levels[0])
    if len(levels) == 1 or m < 2 * k:
        old = spread(m, k)
    else:
        # At m=2k the normal spread is exactly all k even indices.
        old = [2 * i for i in tiered((m + 1) // 2, levels[1:], k)]
    return old + list(range(m, n))


class TieredTail(EagerTail):
    def sites(self, n):
        return tiered(n)

    @classmethod
    def restore(cls, data):
        from script_core.pooled_key8 import HEADER, PooledKey8

        parsed = PooledKey8.restore(data)
        result = cls()
        result.n = parsed.n
        sites = result.sites(result.n)
        if parsed.pending or sites != [
            HEADER.unpack_from(v)[0] // 1000 for v in parsed.entries.values()
        ]:
            raise ValueError("invalid tiered archive")
        result.entries = dict(zip(sites, parsed.entries.values(), strict=True))
        return result
