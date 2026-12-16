"""Run steps 1-4 for one image and one query, and save the results."""

import json
import os
import time

import numpy as np
from PIL import Image

from src.models.vlm import highlight_mask
from src.models.detector import draw_boxes
from src.pipeline.propose import step1_propose
from src.pipeline.reason import step2_reason
from src.pipeline.score import step3_score
from src.pipeline.ground import step4_ground



def run_sample(img, query, det, seg, theta=0.5, out_dir=None, part_hints=True):
    t0 = time.perf_counter()
    img = img.convert("RGB")

    # names, objects = step1_propose(img, det)
    # _, affordance = step2_reason(query)
    # chosen = step3_score(img, objects, affordance, query=query)

    target, affordance = step2_reason(query)
    names, objects = step1_propose(img, det, extra=[target] if target else None)
    chosen = step3_score(img, objects, affordance, query=query, target=target)

    final, candidates, kept, step4_calls = step4_ground(
        img, chosen, affordance, theta, det, seg, part_hints=part_hints, query=query)

    log = {
        "query": query,
        "target": target,
        "affordance": affordance,
        "listed_objects": names,
        "objects": [{"name": o["name"], "box": o["box"], "a": round(o["a"], 4)} for o in objects],
        "chosen": [o["name"] for o in chosen],
        "candidates": [
            {"object": c["object"], "part": c["part"], "box": c["box"], "b": round(c["b"], 4)} for c in candidates
        ],
        "kept": [f"{c['object']}: {c['part']}" for c in kept],
        "vlm_calls": 3 + step4_calls,   # list objects + affordance + one comparison, then step 4
        "time_sec": round(time.perf_counter() - t0, 2),
    }

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        Image.fromarray((final * 255).astype(np.uint8)).save(os.path.join(out_dir, "mask.png"))
        highlight_mask(img, final).save(os.path.join(out_dir, "mask_overlay.png"))
        labelled = {f"{i} {o['name']} a={o['a']:.2f}": [o["box"]] for i, o in enumerate(objects)}
        draw_boxes(img, labelled).save(os.path.join(out_dir, "step1_objects.png"))
        with open(os.path.join(out_dir, "log.json"), "w") as f:
            json.dump(log, f, indent=2)

    return final, log


if __name__ == "__main__":
    from src.models.detector import Detector
    from src.models.segmenter import Segmenter

    det = Detector()
    seg = Segmenter()

    img = Image.open("dataset/test.png")
    mask, log = run_sample(img, "I need to preheat the oven.", det, seg, theta=0.5, out_dir="output/test")
    print(json.dumps(log, indent=2))