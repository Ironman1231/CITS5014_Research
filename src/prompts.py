"""Load prompt templates from the prompts/ folder."""

import os

PROMPT_DIR = "prompts"


def load_prompt(prompt_name, **values):
    """Read prompts/<prompt_name>.md and fill in {placeholders}.

    Example: load_prompt("parse_request", query="Please hand me a knife.")
    """
    with open(os.path.join(PROMPT_DIR, f"{prompt_name}.md")) as f:
        text = f.read().strip()
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text