"""Step 1: list the objects in the image and find their boxes."""

from src.models.vlm import ask


def parse_list(text: str, limit: int = 15) -> list:
    """Turn 'oven, pot, person' (or one item per line) into ['oven', 'pot', 'person']."""
    names = []
    for item in text.replace("\n", ",").split(","):
        item = item.strip(" .-*\"'").lower()
        if item and item not in names:
            names.append(item)
    return names[:limit]


def step1_propose(img, det, extra=None):
    """Return (names the VLM listed, [{"name", "box"}, ...] that Rex-Omni found).

    extra: names to detect in addition to the VLM's list, e.g. an object named in the request.
    """
    answer = ask(
        img,
        "List the distinct physical objects visible in this image. "
        "Answer with a comma-separated list of short object names (1-3 words each), and nothing else.",
    )
    names = parse_list(answer)
    for n in extra or []:
        n = n.strip().lower()
        if n and n not in names:
            names.append(n)
    found = det.detect(img, names)
    objects = [{"name": n, "box": b} for n, boxes in found.items() for b in boxes]
    return names, objects