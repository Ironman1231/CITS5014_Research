"""Reader for the RAGNet 3DOI easy-reasoning set (3doi_easy_reasoning_val.pkl)."""

import os
import pickle

from PIL import Image

BROKEN = {"EK_frame_0000040462.jpg"}  # known broken image in this set


class ThreeDOI:
    def __init__(self, pkl_path: str = "dataset/3doi_easy_reasoning_val.pkl"):
        with open(pkl_path, "rb") as f:
            items = pickle.load(f)
        self.items = [it for it in items if os.path.basename(it["frame_path"]) not in BROKEN]

    def __len__(self):
        return len(self.items)

    def id_of(self, idx):
        stem = os.path.splitext(os.path.basename(self.items[idx]["frame_path"]))[0]
        return f"{idx:04d}_{stem}"

    def __getitem__(self, idx):
        it = self.items[idx]
        # The pkl stores paths like "./dataset/3doi/images/xxx.jpg", relative to the project root
        stem = os.path.splitext(os.path.basename(it["frame_path"]))[0]
        return {
            "id": f"{idx:04d}_{stem}",          # index first, so two questions on one image never share a folder
            "image": Image.open(it["frame_path"]).convert("RGB"),
            "image_path": it["frame_path"],
            "gt_mask_path": it["mask_path"],
            "query": it["question"],
            "object_class": it["task_object_class"],
        }


if __name__ == "__main__":
    ds = ThreeDOI()
    print(len(ds), "samples")
    s = ds[0]
    print(s["id"], "|", s["query"], "|", s["object_class"], "|", s["image"].size)