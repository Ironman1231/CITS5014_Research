"""Rex-Omni wrapper: find boxes for objects (step 1) and for parts inside a chosen object (step 4)."""

from PIL import Image, ImageDraw
from rex_omni import RexOmniWrapper


class Detector:
    def __init__(self, model_path: str = "IDEA-Research/Rex-Omni"):
        # Loaded once; reuse the same Detector for every image.
        self.model = RexOmniWrapper(
            model_path=model_path,
            backend="transformers",
            max_tokens=4096,
            temperature=0.0,
            top_p=0.05,
            top_k=1,
            repetition_penalty=1.05,
            attn_implementation="sdpa"
        )

    def detect(self, image: Image.Image, names: list) -> dict:
        """Find every name in the image.

        Returns {name: [[x1, y1, x2, y2], ...]} in pixels of `image`.
        A name Rex-Omni could not find maps to an empty list.
        """
        boxes = {name: [] for name in names}
        if not names:
            return boxes
        result = self.model.inference(images=image, task="detection", categories=list(names))[0]
        for name, preds in result.get("extracted_predictions", {}).items():
            for p in preds:
                coords = p.get("coords", [])
                if len(coords) == 4:  # skip malformed outputs
                    boxes.setdefault(name, []).append([float(v) for v in coords])
        return boxes

    def detect_in_box(self, image: Image.Image, box, names: list, pad: float = 0.05) -> dict:
        """Find `names` only inside `box` (e.g. the parts of one chosen object).

        The box is cropped (with a small margin), Rex-Omni runs on the crop,
        and the results are shifted back to full-image pixels.
        """
        W, H = image.size
        x1, y1, x2, y2 = box
        pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
        cx1, cy1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
        cx2, cy2 = min(W, int(x2 + pw)), min(H, int(y2 + ph))

        # Rex-Omni (Qwen2.5-VL) needs each side > 28 px; thin objects (e.g. a knife
        # lying flat) can give a crop that is too small, so grow it around its centre.
        MIN_SIDE = 56
        cx1, cy1, cx2, cy2 = int(cx1), int(cy1), int(cx2), int(cy2)
        if cx2 - cx1 < MIN_SIDE:
            c = (cx1 + cx2) // 2
            cx1 = max(0, c - MIN_SIDE // 2) # grow left from the centre, stop at the left edge
            cx2 = min(image.width, cx1 + MIN_SIDE) # extend right by MIN_SIDE, stop at the right edge
            cx1 = max(0, cx2 - MIN_SIDE) # if the right edge cut it short, shift left to keep MIN_SIDE
        if cy2 - cy1 < MIN_SIDE:
            c = (cy1 + cy2) // 2
            cy1 = max(0, c - MIN_SIDE // 2)
            cy2 = min(image.height, cy1 + MIN_SIDE)
            cy1 = max(0, cy2 - MIN_SIDE)

        found = self.detect(image.crop((cx1, cy1, cx2, cy2)), names)
        return {
            name: [[b[0] + cx1, b[1] + cy1, b[2] + cx1, b[3] + cy1] for b in bs]
            for name, bs in found.items()
        }


def draw_boxes(image: Image.Image, boxes: dict) -> Image.Image:
    """Draw every box with its name and index, for checking results by eye."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for name, bs in boxes.items():
        for k, b in enumerate(bs):
            draw.rectangle(b, outline="red", width=3)
            draw.text((b[0] + 4, b[1] + 4), f"{name} {k}", fill="red")
    return out


if __name__ == "__main__":
    img = Image.open("dataset/test.png")
    det = Detector()

    objects = det.detect(img, ["oven", "pot", "person"])
    print("objects:", objects)
    draw_boxes(img, objects).save("check_objects.png")

    if objects.get("oven"):
        parts = det.detect_in_box(img, objects["oven"][0], ["knob", "door", "control panel"])
        print("oven parts:", parts)
        draw_boxes(img, parts).save("check_parts.png")