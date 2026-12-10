"""Per-sample IoU, mask sizes and what the pipeline chose, worst first."""

import json
import os
import sys

import numpy as np
from PIL import Image

root = sys.argv[1]
rows = []
for name in sorted(os.listdir(root)):
    d = os.path.join(root, name)
    if not os.path.exists(os.path.join(d, "mask.png")):
        continue
    p = np.array(Image.open(os.path.join(d, "mask.png")).convert("L")) > 127
    g = np.array(Image.open(os.path.join(d, "gt_mask.png")).convert("L")) > 127
    if p.shape != g.shape:
        print(f"SHAPE MISMATCH {name}: pred {p.shape} gt {g.shape}")
        continue
    union = (p | g).sum()
    iou = (p & g).sum() / union if union else 0.0
    with open(os.path.join(d, "log.json")) as f:
        log = json.load(f)
    rows.append((iou, name, p.mean() * 100, g.mean() * 100, log["affordance"], log["chosen"], log["kept"][:3]))

rows.sort()
for iou, name, pa, ga, aff, chosen, kept in rows[:15]:
    print(f"IoU {iou:.2f} | pred {pa:5.1f}% gt {ga:5.1f}% | {name} | aff: {aff} | chosen: {chosen} | kept: {kept}")
print(f"\nmean pred area: {np.mean([r[2] for r in rows]):.1f}%   mean gt area: {np.mean([r[3] for r in rows]):.1f}%")
print(f"IoU = 0 samples: {sum(r[0] == 0 for r in rows)} / {len(rows)}")