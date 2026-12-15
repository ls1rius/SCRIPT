"""Keep full prompts for the reader while pooling intact options for long BGE queries."""
import re
import numpy as np


def option_queries(prompt):
    marks = list(re.finditer(r"\n\(([A-D])\) ", prompt))
    if [m.group(1) for m in marks] != list("ABCD"):
        raise ValueError("expected four complete options")
    stem = prompt[:marks[0].start()]
    if not stem.strip():
        raise ValueError("empty question")
    stops = [m.start() for m in marks[1:]] + [len(prompt)]
    if any(not prompt[m.end():stop].strip() for m, stop in zip(marks, stops)):
        raise ValueError("empty option")
    parts = [stem+prompt[m.start():stop] for m, stop in zip(marks, stops)]
    if stem + ''.join(part[len(stem):] for part in parts) != prompt:
        raise ValueError("lossy question split")
    return parts


def pool(vectors):
    v = np.asarray(vectors, dtype=np.float32)
    if v.ndim != 2 or len(v) != 4 or not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5):
        raise ValueError("expected four normalized retrieval vectors")
    center = v.mean(axis=0)
    norm = np.linalg.norm(center)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("degenerate pooled vector")
    return center/norm


def cached_queries(encode, records):
    """Search.find uses singleton queries. Document embedding batches are untouched."""
    cache = {}
    for record in records.values():
        prompt = record['question']
        if prompt in cache or record['parts'] != option_queries(prompt):
            raise ValueError("invalid query archive")
        vector = pool(record['vectors'])
        if vector.tolist() != record['pooled']:
            raise ValueError("changed retrieval vector")
        cache[prompt] = vector[None, :]

    def wrapped(texts):
        if len(texts) == 1 and texts[0] in cache:
            return cache[texts[0]].copy()
        return encode(texts)
    return wrapped
