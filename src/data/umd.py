"""Reader for the preprocessed UMD Part-Affordance set (output of A4-Agent's preprocess_umd_new.py).

Expected layout:
    dataset/umd/<tool>_<id>/<tool>_<id>_<frame>_rgb.jpg
    dataset/umd/<tool>_<id>/<tool>_<id>_<frame>_<affordance>_gt_mask.png
"""

import os

from PIL import Image


class UMD:
    def __init__(self, root: str = "dataset/umd"):
        self.root = root
        self.masks = []
        for tool_dir in sorted(os.listdir(root)):
            folder = os.path.join(root, tool_dir)
            if os.path.isdir(folder):
                for name in sorted(os.listdir(folder)):
                    if name.endswith("_gt_mask.png"):
                        self.masks.append(os.path.join(folder, name))

    def __len__(self):
        return len(self.masks)

    def id_of(self, idx):
        """Sample id without loading the image, e.g. 'bowl_01_00000003_rgb_contain'."""
        stem = os.path.basename(self.masks[idx])[: -len("_gt_mask.png")]
        base, affordance = stem.rsplit("_", 1)
        return f"{base}_rgb_{affordance}"

    def __getitem__(self, idx):
        mask_path = self.masks[idx]
        # e.g. "ladle_02_00000003_grasp_gt_mask.png" -> base "ladle_02_00000003", affordance "grasp"
        stem = os.path.basename(mask_path)[: -len("_gt_mask.png")]
        base, affordance = stem.rsplit("_", 1)
        image_path = os.path.join(os.path.dirname(mask_path), base + "_rgb.jpg")
        return {
            "id": f"{base}_rgb_{affordance}",   # same folder name A4-Agent used, so results line up
            "image": Image.open(image_path).convert("RGB"),
            "image_path": image_path,
            "gt_mask_path": mask_path,
            "query": f"Find the part of the object in the center of the image that can {affordance}.",
            "object_class": base.split("_")[0],
        }

    def load_by_id(self, sample_id):
        """Find a sample by its id, e.g. 'bowl_01_00000003_rgb_contain'."""
        base, affordance = sample_id.rsplit("_rgb_", 1)
        tool_dir = base.rsplit("_", 1)[0]  # 'bowl_01_00000003' -> 'bowl_01'
        mask_path = os.path.join(self.root, tool_dir, f"{base}_{affordance}_gt_mask.png")
        return self[self.masks.index(mask_path)]


if __name__ == "__main__":
    ds = UMD()
    print(len(ds), "samples")
    s = ds[0]
    print(s["id"], "|", s["query"], "|", s["object_class"], "|", s["image"].size)