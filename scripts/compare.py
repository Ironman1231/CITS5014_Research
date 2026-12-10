"""Compare two result folders sample by sample, and sort out why ours loses.

Usage (from the project root):
    python scripts/compare.py output/umd/object_first_v6_theta09 output/umd/a4_same50
"""

import json
import os
import sys

import numpy as np
from PIL import Image


def load_mask(path, shape=None):
    img = Image.open(path).convert("L")
    if shape is not None and img.size != (shape[1], shape[0]):
        img = img.resize((shape[1], shape[0]), Image.NEAREST)
    return np.array(img) > 127


def iou(pred, gt):
    union = (pred | gt).sum()
    return (pred & gt).sum() / union if union else 1.0


def box_mask(box, shape):
    m = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    m[max(0, y1):y2, max(0, x1):x2] = True
    return m


def diagnose(log, gt):
    """Why did we lose? The target object is taken to be the SMALLEST detected box that
    contains at least half of the ground-truth pixels (a table box also contains the tool,
    so the smallest one is the tool itself)."""
    if gt.sum() == 0:
        return "empty ground truth"
    covering = [o for o in log["objects"] if (gt & box_mask(o["box"], gt.shape)).sum() / gt.sum() >= 0.5]
    if not covering:
        return "target not detected"
    area = lambda o: (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1])
    target = min(covering, key=area)
    chosen = [o for o in log["objects"] if o["name"] in log["chosen"]]
    if any(o["box"] == target["box"] for o in chosen):
        return "right object, wrong part"
    return "wrong object"


ours_dir, a4_dir = sys.argv[1], sys.argv[2]
rows = []
for name in sorted(os.listdir(ours_dir)):
    o, a = os.path.join(ours_dir, name), os.path.join(a4_dir, name)
    if not (os.path.exists(os.path.join(o, "mask.png")) and os.path.exists(os.path.join(a, "mask.png"))):
        continue
    gt = load_mask(os.path.join(o, "gt_mask.png"))
    iou_ours = iou(load_mask(os.path.join(o, "mask.png"), gt.shape), gt)
    iou_a4 = iou(load_mask(os.path.join(a, "mask.png"), gt.shape), gt)
    with open(os.path.join(o, "log.json")) as f:
        log = json.load(f)

    reason = diagnose(log, gt)
    rows.append((iou_a4 - iou_ours, name, iou_ours, iou_a4, reason, log["chosen"], log["kept"][:2]))

print(f"samples compared: {len(rows)}")
print(f"mean IoU  ours: {np.mean([r[2] for r in rows]):.3f}   A4-Agent: {np.mean([r[3] for r in rows]):.3f}")
print(f"ours better: {sum(r[0] < -0.1 for r in rows)}   about equal: {sum(abs(r[0]) <= 0.1 for r in rows)}   A4 better: {sum(r[0] > 0.1 for r in rows)}")

losses = [r for r in rows if r[0] > 0.1]
print("\nwhere A4-Agent is better by > 0.1, grouped by reason:")
for reason in ["wrong object", "target not detected", "right object, wrong part", "empty ground truth"]:
    group = [r for r in losses if r[4] == reason]
    print(f"  {reason}: {len(group)}  (IoU lost: {sum(r[0] for r in group):.2f})")

print("\nbiggest losses:")
for diff, name, io, ia, reason, chosen, kept in sorted(losses, reverse=True)[:15]:
    print(f"  ours {io:.2f}  A4 {ia:.2f} | {reason:24s} | {name} | chosen: {chosen} | kept: {kept}")