import os
from dotenv import load_dotenv
from openai import OpenAI
import base64
from PIL import Image, ImageDraw, ImageFont
import io
import math
import numpy as np

load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("API_BASE_URL") or None
)
MODEL = "gpt-4o"

def image_to_data_url(image: Image.Image) -> str:
    """convert a PIL image into a base64 data URL that the OpenAI API accepts"""
    buffer = io.BytesIO()    # create a in-memory file which is used to store image in RAM instead of in disk
    image.convert("RGB").save(buffer, format="PNG")    # convert image to RGB channles and save them to buffer
    # first, .b64encode() converts raw bytes to 64 printable characters (A-Z a-z 0-9 + /) and return bytes (e.g. b'iVBOR...'), then .decode() turns the result from bytes into a normal bytes can JSON needs string
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def ask(image: Image.Image, question: str, max_tokens: int = 300) -> str:
    """send and image and a question to the vlm and return its text answer"""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image)}}
                ]
            }
        ],
        temperature=0,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content

def ask_text(question: str, max_tokens: int = 100) -> str:
    """Send a text-only question to the model and return its answer."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        temperature=0,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content

# NOTE: Not used in the main pipeline since v7 (kept for ablation).
# Returns P(Yes) / (P(Yes) + P(No)) from logprobs for a single Yes/No question.
# Used with draw_box in v1-v6 to score each object independently.
# Replaced by choose() / choose_images(), which compare all options at once.
def p_yes(image: Image.Image, question: str) -> float:
    """ask a yes/no question about the image and return P(yes), between 0 and 1."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question + " Answer with only Yes or No."},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image)}}
                ]
            }
        ],
        temperature=0,
        max_tokens=1,
        logprobs=True,
        top_logprobs=5,
    )
    top = response.choices[0].logprobs.content[0].top_logprobs
    prob_yes = sum(math.exp(t.logprob) for t in top if t.token.strip().lower() == "yes")
    prob_no = sum(math.exp(t.logprob) for t in top if t.token.strip().lower() == "no")
    if prob_yes + prob_no == 0:
        return 0.0
    return prob_yes / (prob_yes + prob_no)

# NOTE: Not used in the main pipeline since v7 (kept for ablation).
# Used in v1-v6 per-object scoring: draw ONE red box per object and ask
# a Yes/No question for each one (NePTune-style). Replaced by
# draw_numbered_boxes + choose(), which scores all objects in a single call.
def draw_box(image: Image.Image, box, color="red", width=4) -> Image.Image:
    """Return a copy of the image with a rectangle drawn on it. box = (x1, y1, x2, y2) in pixels."""
    boxed = image.convert("RGB").copy()
    ImageDraw.Draw(boxed).rectangle(box, outline=color, width=width)
    return boxed


def highlight_mask(image: Image.Image, mask, color=(255, 0, 0), alpha=0.5) -> Image.Image:
    """Return a copy of the image with the mask region tinted. mask = 2D array of True/False, same size as the image."""
    img = np.array(image.convert("RGB")).astype(np.float32)
    m = np.asarray(mask, dtype=bool)
    img[m] = (1 - alpha) * img[m] + alpha * np.array(color, dtype=np.float32)
    return Image.fromarray(img.astype(np.uint8))

def draw_numbered_boxes(image: Image.Image, boxes, color="red", width=3) -> Image.Image:
    """Draw boxes labelled 1, 2, 3, ... on a copy of the image."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=max(14, image.width // 40))
    for i, b in enumerate(boxes, start=1):
        draw.rectangle(b, outline=color, width=width)
        x, y = b[0] + 3, b[1] + 3
        l, t, r, bt = draw.textbbox((x, y), str(i), font=font)
        draw.rectangle((l - 2, t - 2, r + 2, bt + 2), fill="white")  # white background so the number is readable
        draw.text((x, y), str(i), fill=color, font=font)
    return out


def choose(image: Image.Image, question: str, n: int) -> list:
    """Ask which of n numbered options is meant; return one probability per option (they sum to 1)."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question + f" Answer with only the number (1-{n})."},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
                ],
            }
        ],
        temperature=0,
        max_tokens=2,
        logprobs=True,
        top_logprobs=20,
    )
    top = response.choices[0].logprobs.content[0].top_logprobs
    probs = [0.0] * n
    for t in top:
        tok = t.token.strip()
        if tok.isdigit() and 1 <= int(tok) <= n:
            probs[int(tok) - 1] += math.exp(t.logprob)
    total = sum(probs)
    if total == 0:  # the model answered with no valid number: treat all options as equally likely
        return [1.0 / n] * n
    return [p / total for p in probs]

def choose_images(images: list, question: str) -> list:
    """Show several numbered images in one request; return one probability per image (they sum to 1)."""
    n = len(images)
    content = [{"type": "text", "text": question + f" Answer with only the option number (1-{n})."}]
    for i, image in enumerate(images, start=1):
        content.append({"type": "text", "text": f"Option {i}:"})
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(image)}})

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_tokens=2,
        logprobs=True,
        top_logprobs=20,
    )
    top = response.choices[0].logprobs.content[0].top_logprobs
    probs = [0.0] * n
    for t in top:
        tok = t.token.strip()
        if tok.isdigit() and 1 <= int(tok) <= n:
            probs[int(tok) - 1] += math.exp(t.logprob)
    total = sum(probs)
    if total == 0:  # the model answered with no valid number: treat all options as equally likely
        return [1.0 / n] * n
    return [p / total for p in probs]

if __name__ == "__main__":
    img = Image.open("dataset/test.png")
    # url = image_to_data_url(img)
    # print(url[:40], "...length:", len(url))
    # answer = ask(img, "List all the objects you can see in this image.")
    # print(answer)
    print("oven: ", p_yes(img, "Is there an oven in this image?"))
    print("bicycle: ", p_yes(img, "Is there a bicycle in this image?"))
