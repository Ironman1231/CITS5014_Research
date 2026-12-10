"""Oracle-object experiment: skip steps 1-3 and give step 4 the correct object.

The correct object is the smallest box found in step 1 (read from an earlier run's log.json)
that covers at least half of the ground-truth pixels. The affordance is reused from that run too,
so only step 4 is re-run.

Usage (from the project root):
    python -m scripts.run_oracle --from output/umd/object_first_v6_theta09 --out output/umd/oracle_object
"""

import argparse
import json
import os
import shutil

import numpy as np
from PIL import Image

from src.data.umd import UMD
from src.models.detector import Detector
from src.models.segmenter import Segmenter
from src.models.vlm import highlight_mask
from src.pipeline.ground import step4_ground


def box_area(o):
    x1, y1, x2, y2 = o["box"]
    return (x2 - x1) * (y2 - y1)


def oracle_object(log, gt):
    """Smallest detected object whose box covers >= 50% of the ground truth; None if there is none."""
    if gt.sum() == 0:
        return None
    covering = []
    for o in log["objects"]:
        x1, y1, x2, y2 = [int(round(v)) for v in o["box"]]
        inside = gt[max(0, y1):y2, max(0, x1):x2].sum()
        if inside / gt.sum() >= 0.5:
            covering.append(o)
    return min(covering, key=box_area) if covering else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="src", required=True, help="an earlier run with log.json per sample")
    parser.add_argument("--out", required=True)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ds = UMD("dataset/umd")
    det = Detector()
    seg = Segmenter()

    names = sorted(n for n in os.listdir(args.src) if os.path.exists(os.path.join(args.src, n, "log.json")))
    for k, name in enumerate(names):
        out_dir = os.path.join(args.out, name)
        if args.resume and os.path.exists(os.path.join(out_dir, "mask.png")):
            continue
        with open(os.path.join(args.src, name, "log.json")) as f:
            log = json.load(f)
        gt = np.array(Image.open(os.path.join(args.src, name, "gt_mask.png")).convert("L")) > 127

        target = oracle_object(log, gt)
        if target is None:  # empty ground truth or target not detected: keep the run's own choice
            target = next(o for o in log["objects"] if o["name"] in log["chosen"])

        img = ds.load_by_id(name)["image"]
        print(f"[{k + 1}/{len(names)}] {name}: oracle object = {target['name']}")
        final, candidates, kept, calls = step4_ground(img, [target], log["affordance"], args.theta, det, seg)

        os.makedirs(out_dir, exist_ok=True)
        Image.fromarray((final * 255).astype(np.uint8)).save(os.path.join(out_dir, "mask.png"))
        highlight_mask(img, final).save(os.path.join(out_dir, "mask_overlay.png"))
        shutil.copy(os.path.join(args.src, name, "gt_mask.png"), os.path.join(out_dir, "gt_mask.png"))
        with open(os.path.join(out_dir, "log.json"), "w") as f:
            json.dump({
                "affordance": log["affordance"],
                "objects": [{"name": target["name"], "box": target["box"], "a": target.get("a", 1.0)}],
                "chosen": [target["name"]],
                "candidates": [{"part": c["part"], "box": c["box"], "b": round(c["b"], 4)} for c in candidates],
                "kept": [f"{c['object']}: {c['part']}" for c in kept],
                "vlm_calls": calls,
            }, f, indent=2)


if __name__ == "__main__":
    main()