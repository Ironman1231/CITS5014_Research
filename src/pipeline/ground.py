"""Step 4: list parts of each chosen object, segment them, then compare all part groups in one VLM call."""

import numpy as np
from PIL import Image

from src.models.vlm import ask, choose_images, highlight_mask
from src.pipeline.propose import parse_list

MAX_GROUPS = 20  # top_logprobs returns at most 20 options


def zoom(img, box, margin=0.2, min_side=512):
    """Crop around box (with a margin) and enlarge it, so small objects are easy to see."""
    x1, y1, x2, y2 = box
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    cx1, cy1 = max(0, int(x1 - mw)), max(0, int(y1 - mh))
    cx2, cy2 = min(img.width, int(x2 + mw)), min(img.height, int(y2 + mh))
    crop = img.crop((cx1, cy1, cx2, cy2))
    scale = max(1.0, min_side / max(crop.size))
    return crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.BICUBIC), (cx1, cy1, cx2, cy2)


def step4_ground(img, chosen, affordance, theta, det, seg, top_groups=1, part_hints=False):
    """Returns (final mask, all candidates, kept candidates, number of VLM calls)."""
    seg.set_image(img)
    candidates = []
    calls = 0

    for obj in chosen:
        crop, _ = zoom(img, obj["box"], margin=0.0)
        hints = " (for example an inner cavity, an opening, a flat surface or an edge)" if part_hints else ""
        answer = ask(
            crop,
            f"This is a {obj['name']}. List its distinct visible parts, "
            f"including any region or surface used to {affordance}{hints}. "
            "Answer with a comma-separated list of short part names, and nothing else.",
        )
        calls += 1
        part_names = parse_list(answer)
        found = det.detect_in_box(img, obj["box"], part_names)

        part_boxes = [(n, b) for n, boxes in found.items() for b in boxes]
        if not part_boxes:  # no parts found: use the whole object as one candidate
            part_boxes = [(obj["name"], obj["box"])]

        for name, box in part_boxes:
            candidates.append({"object": obj["name"], "obj_box": obj["box"], "part": name, "box": box,
                               "mask": seg.segment_box(box), "b": 0.0})

    # group candidates by (object, part name): e.g. all 7 "control knobs" form one group
    groups = {}
    for c in candidates:
        groups.setdefault((c["object"], c["part"]), []).append(c)
    groups = list(groups.values())[:MAX_GROUPS]

    # one zoomed view per group, with every member of the group highlighted
    if len(groups) > 1:
        views = []
        for g in groups:
            union = np.zeros((img.height, img.width), dtype=bool)
            for c in g:
                union |= c["mask"]
            views.append(zoom(highlight_mask(img, union), g[0]["obj_box"])[0])
        names = sorted({g[0]["object"] for g in groups})
        probs = choose_images(
            views,
            f"Each option highlights a different part of the {' / '.join(names)} in red. "
            f"Which option highlights the part a person would use to {affordance}?",
        )
        calls += 1
    else:
        probs = [1.0] * len(groups)

    for g, p in zip(groups, probs):
        for c in g:
            c["b"] = p

    # keep the most likely group(s)
    ranked = sorted(zip(groups, probs), key=lambda gp: gp[1], reverse=True)
    kept = [c for g, _ in ranked[:top_groups] for c in g]

    final = np.zeros((img.height, img.width), dtype=bool)
    for c in kept:
        final |= c["mask"]
    return final, candidates, kept, calls