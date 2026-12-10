"""Step 2: turn the query into an affordance (text only)."""

from src.models.vlm import ask_text


def step2_affordance(query: str) -> str:
    answer = ask_text(
        f'Here is a request about using an object: "{query}"\n'
        "What single action must the target object part support? "
        'Answer with one short verb or verb phrase only (e.g. "grasp", "cut", "contain", "pour", '
        '"turn on and set the temperature"), and nothing else.'
    )
    return answer.strip().strip(".\"'").lower()