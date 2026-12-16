"""Step 3: compare all objects in one VLM call and keep the most likely one(s)."""

from src.models.vlm import choose, draw_numbered_boxes

MAX_OBJECTS = 20  # top_logprobs returns at most 20 options


def step3_score(img, objects, affordance, query=None, target=None, max_objects=1):
    """Adds "a" (relative probability, all a's sum to 1) to every object; returns the best one(s).

    target: the object named in the request (from step 2), or None if no object is named.
    """
    if not objects:
        return []
    shown = objects[:MAX_OBJECTS]
    request = f'Request: "{query}"\n' if query else ""
    if target:
        question = request + f"Which numbered object in the image is the {target} this request is about?"
    else:
        question = request + (
            f"Which numbered object in the image is the one this request is about, "
            f"and can be used to {affordance}?"
        )
    probs = choose(draw_numbered_boxes(img, [o["box"] for o in shown]), question, len(shown))
    for o, p in zip(shown, probs):
        o["a"] = p
    for o in objects[MAX_OBJECTS:]:
        o["a"] = 0.0
    return sorted(objects, key=lambda o: o["a"], reverse=True)[:max_objects]