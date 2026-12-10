"""Run the object-first pipeline over a dataset.

Usage (from the project root):
    python -m scripts.run --dataset umd --limit 50
"""

import argparse
import json
import os
import shutil
import traceback

import numpy as np

from src.data.threedoi import ThreeDOI
from src.data.umd import UMD
from src.models.detector import Detector
from src.models.segmenter import Segmenter
from src.pipeline.run_sample import run_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["umd", "3doi"], default="umd")
    parser.add_argument("--out", default=None, help="default: output/<dataset>/object_first")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None, help="only run N samples, spread evenly over the dataset")
    parser.add_argument("--resume", action="store_true", help="skip samples that already have mask.png")
    parser.add_argument("--exclude-from", default=None, help="a result folder; its samples are never picked (e.g. the dev set)")
    parser.add_argument("--part-hints", action="store_true", help="add example regions when listing parts (UMD-specific ablation)")
    args = parser.parse_args()

    if args.dataset == "umd":
        ds = UMD("dataset/umd")
    else:
        ds = ThreeDOI("dataset/3doi/3doi_easy_reasoning_val.pkl")
    args.out = args.out or f"output/{args.dataset}/object_first"

    # samples we may pick from: everything except the ones in --exclude-from
    pool = list(range(len(ds)))
    if args.exclude_from:
        excluded = set(os.listdir(args.exclude_from))
        pool = [i for i in pool if ds.id_of(i) not in excluded]

    # with --limit, pick N indices spread evenly over the pool (same N -> same samples every time)
    if args.limit is None or args.limit >= len(pool):
        indices = pool
    else:
        indices = [pool[k] for k in np.linspace(0, len(pool) - 1, args.limit).astype(int)]

    n = len(indices)
    print(f"{n} of {len(ds)} samples -> {args.out}")

    det = Detector()
    seg = Segmenter()
    os.makedirs(args.out, exist_ok=True)

    for i, idx in enumerate(indices):
        s = ds[idx]
        sample_dir = os.path.join(args.out, s["id"])
        if args.resume and os.path.exists(os.path.join(sample_dir, "mask.png")):
            continue
        print(f"[{i + 1}/{n}] {s['id']}: {s['query']}")
        try:
            run_sample(s["image"], s["query"], det, seg, theta=args.theta, out_dir=sample_dir,
                       part_hints=args.part_hints)
            shutil.copy(s["gt_mask_path"], os.path.join(sample_dir, "gt_mask.png"))
        except Exception:
            # one failed sample (e.g. an API error) should not stop the whole run
            with open(os.path.join(args.out, "errors.txt"), "a") as f:
                f.write(f"{s['id']}\n{traceback.format_exc()}\n")
            print("  failed, see errors.txt")

    # cost summary over all finished samples
    calls, secs, done = 0, 0.0, 0
    for name in sorted(os.listdir(args.out)):
        log_path = os.path.join(args.out, name, "log.json")
        if os.path.exists(log_path):
            with open(log_path) as f:
                log = json.load(f)
            calls += log["vlm_calls"]
            secs += log["time_sec"]
            done += 1
    if done:
        print(f"finished: {done}  mean VLM calls: {calls / done:.1f}  mean time: {secs / done:.1f}s")


if __name__ == "__main__":
    main()