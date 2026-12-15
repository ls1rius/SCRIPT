"""Only fixed image separators. Neither elapsed times nor an order assertion."""


def untimed_content(count, question):
    if count < 1:
        raise ValueError("empty visual input")
    items = [{"type": "text", "text": "These frames are from a single video. "}]
    for _ in range(count):
        items.extend([{"type": "text", "text": "Frame:"}, {"type": "image"}])
    items.append({"type": "text", "text": question})
    return items
