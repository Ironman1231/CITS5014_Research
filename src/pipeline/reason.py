"""Step 2: turn the query into an affordance (text only)."""

import json
import re

from src.models.vlm import ask_text
from src.prompts import load_prompt


def step2_reason(query):
    """Read the request and return (object_name or None, action)."""
    answer = ask_text(load_prompt("parse_request", query=query))

    match = re.search(r"\{.*\}", answer, re.S)       # keep only the {...} part
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}

    obj = data.get("object")
    if not isinstance(obj, str) or obj.strip().lower() in ("", "null", "none"):
        obj = None
    action = data.get("action") or answer.strip()   # fall back to the raw answer
    if obj:
        obj = re.sub(r"^(a|an|the)\s+", "", obj.strip(), flags=re.I)   # drop a leading article
    return (obj.strip() if obj else None), str(action).strip().lower()