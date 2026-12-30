"""
    Oracle tests: replace Step 3 and Step 4 with a choice made from the ground truth

    -- oracle object: Step 3 picks the correct object (smalles detected box covering
        at least 50% of the GT); Step 4 runs as usual.
    --oracle part : Step 3 keeps the pipeline's choice; Step 4 lists, detects and
        segments parts as usual, then picks the part group with the highest IoU
        against the GT instead of asking the VLM.

Reuse a normal run's log.json, so Step 1-3 are not run again.

Usage:
    ython -m scripts.oracle --oracle object --dataset umd --limit 50 \
        --run output/umd/dev50_step4 --out output/umd/oracle_object50
"""

import argparse
import json
import os

import numpy as np
from PIL import Image

from src.data.threedoi import ThreeDOI
from src.data.umd import UMD
from src.models.detector import Detector
from src.models.segmenter import Segmenter
from src.models.vlm import highlight_mask
from src.pipeline.ground import step4_ground

def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 0.0

def oracle_object(objects, gt, min_cover=0.5):
    """Smallest detected box covering at least min_cover of the GT pixels, or None."""
    total = gt.sum()
    if total == 0:
        return None
    best = None
    for o in objects:
        x1, y1, x2, y2 = (int(round(v)) for v in o["box"])
        cover = gt[max(0, y1):y2, max(0, x1):x2].sum() / total
        area = (x2 - x1) * (y2 - y1)
        if cover >= min_cover and (best is None or area < best[0]):
            best = (area, o)
    return best[1] if best else None

def oracle_part(candidates, gt):
    """Union mask and name of the (object, part) group with the highest IoU against the Gt."""
    groups = {}
    for c in candidates:
        key = (c["object"], c["part"])
        groups[key] = groups[key] | c["mask"] if key in groups else c["mask"].copy()
    key, mask = max(groups.items(), key=lambda kv: iou(kv[1], gt))
    return mask, f"{key[0]}: {key[1]}"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", choices=["object", "part", "none"], required=True)
    parser.add_argument("--dataset", choices=["umd", "3doi"], required=True)
    parser.add_argument("--limit", type= int, required=True, help="same --limit as the reused run")
    parser.add_argument("--run", required=True, help="output folder of a normal run")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.dataset == "umd":
        data = UMD("dataset/umd")
    else:
        data = ThreeDOI("dataset/3doi/3doi_easy_reasoning_val.pkl")
    idx = np.linspace(0, len(data) - 1, args.limit).astype(int) # same samples as run.py
    det, seg = Detector(), Segmenter()

    counts = {}
    for i in idx:
        s = data[i]
        run_dir = os.path.join(args.run, s["id"])
        out_dir = os.path.join(args.out, s["id"])
        if not os.path.exists(os.path.join(run_dir, "log.json")):
            print("no log, skipped:", s["id"])
            continue
        if args.resume and os.path.exists(os.path.join(out_dir, "mask.png")):
            continue

        with open(os.path.join(run_dir, "log.json")) as f:
            log = json.load(f)
        if not log["objects"]:
            print("no objects detected, skipped:", s["id"])
            continue
        gt_img = Image.open(os.path.join(run_dir, "gt_mask.png"))
        gt = np.array(gt_img.convert("L")) > 127
        img = s["image"].convert("RGB")
        step3 = max(log["objects"], key=lambda o: o["a"]) # the pipeline's Step 3 choice

        # Step 3: the pipline's object, or the oracle object
        obj, kind = step3, "pipeline object"
        if args.oracle == "object":
            o = oracle_object(log["objects"], gt)
            if o is None:
                kind = "fallback (target not detected or empty GT)"
            else:
                obj = o
                kind = "same as step 3" if o["box"] == step3["box"] else "fixed by oracle"

        # Step 4: always list, detect and segment parts as usual
        final, candidates, kept, calls = step4_ground(
            img, [obj], log["affordance"], theta=0.5, det=det, seg=seg,
            part_hints=False, query=log["query"])
        kept_name = kept[0]["object"] + ": " + kept[0]["part"] if kept else ""

        # Step 4 choice: the VLM's, or the oracle part group
        if args.oracle == "part":
            if gt.sum() == 0 or not candidates:
                kind = "fallback (empty GT)"
            else:
                final, part_name = oracle_part(candidates, gt)
                kind = "same as step 4" if part_name == kept_name else "fixed by oracle"
                kept_name = part_name
        counts[kind] = counts.get(kind, 0) + 1

        os.makedirs(out_dir, exist_ok=True)
        Image.fromarray((final * 255).astype(np.uint8)).save(os.path.join(out_dir, "mask.png"))
        gt_img.save(os.path.join(out_dir, "gt_mask.png"))
        highlight_mask(img, final).save(os.path.join(out_dir, "mask_overlay.png"))
        with open(os.path.join(out_dir, "log.json"), "w") as f:
            json.dump({"query": log["query"], "affordance": log["affordance"], "oracle": args.oracle,
                       "kind": kind, "object": obj["name"], "kept": kept_name}, f, indent=2)
        print(f"{s['id']} | {kind} | {obj['name']} | {kept_name}")

    print("\n", counts)

if __name__ == "__main__":
    main()