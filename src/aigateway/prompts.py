"""How a question becomes chat messages. Variant 0 is canonical; others are paraphrased wrappers."""

from __future__ import annotations

from typing import Any

WRAPPERS = {
    "mmlu": (
        "{q}\n\nAnswer with the letter of the correct option.",
        "Pick the right option and reply with its letter only.\n\n{q}",
        "Multiple choice question:\n{q}\nWhich letter is correct?",
    ),
    "gsm8k": (
        "{q}\n\nGive the final answer as a number.",
        "Solve this word problem and reply with just the number.\n\n{q}",
        "Math question: {q}\nWhat is the numeric answer?",
    ),
}


def messages(question: dict[str, Any], variant: int = 0) -> list[dict[str, str]]:
    templates = WRAPPERS[question["source"]]
    text = templates[variant % len(templates)].format(q=question["question"])
    return [{"role": "user", "content": text}]
