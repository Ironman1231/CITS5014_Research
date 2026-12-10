"""SAM2 wrapper: turn a part box into a pixel mask (step 4)."""

import numpy as np
import torch
from PIL import Image
from sam2.sam2_image_predictor import SAM2ImagePredictor


class Segmenter:
    def __init__(self, model_id: str = "facebook/sam2.1-hiera-large"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id, device=self.device)
        # bfloat16 where the GPU supports it (e.g. RTX 4090), float16 otherwise (e.g. V100)
        if self.device == "cuda" and torch.cuda.is_bf16_supported():
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float16

    def _ctx(self):
        return torch.autocast(self.device, dtype=self.dtype, enabled=(self.device == "cuda"))

    def set_image(self, image: Image.Image):
        """Encode the image once. Call this before segmenting any boxes in it."""
        with torch.inference_mode(), self._ctx():
            self.predictor.set_image(np.array(image.convert("RGB")))

    def segment_box(self, box) -> np.ndarray:
        """Return a True/False mask (H x W) for the thing inside box = [x1, y1, x2, y2]."""
        with torch.inference_mode(), self._ctx():
            masks, scores, _ = self.predictor.predict(
                box=np.array(box, dtype=np.float32),
                multimask_output=False,
            )
        return masks[0].astype(bool)


if __name__ == "__main__":
    from detector import Detector
    from vlm import highlight_mask

    img = Image.open("dataset/test.png")

    det = Detector()
    seg = Segmenter()

    oven_box = det.detect(img, ["oven"])["oven"][0]
    knobs = det.detect_in_box(img, oven_box, ["knob"])["knob"]
    print(f"found {len(knobs)} knobs")

    seg.set_image(img)
    for k, box in enumerate(knobs[:3]):
        mask = seg.segment_box(box)
        print(f"knob {k}: {mask.sum()} pixels")
        highlight_mask(img, mask).save(f"dataset/check_mask_{k}.png")