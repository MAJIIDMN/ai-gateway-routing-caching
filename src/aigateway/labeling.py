"""Routing labels from answer pairs: ask the cheap and the strong model, grade both, keep the gap.

A question is labelled `needs_strong` when the cheap model gets it wrong and the strong model gets it
right, the win-based labelling RouteLLM uses. The judge is exact match against the gold answer
(both datasets have one), so no LLM judge is needed; `judge` is the seam to swap one in.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import Any

from gatewaykit.config import load_config
from gatewaykit.core.registry import StageSpec
from gatewaykit.core.schemas import ChatCompletionRequest
from gatewaykit.gateway import Gateway

from aigateway.prompts import messages

_EXPLICIT_LETTER = re.compile(r"\b(?:answer|option|choice)(?:\s+is)?\s*:?\s*\(?([A-Da-d])\b", re.I)
_ONLY_LETTER = re.compile(r"^\(?([A-Da-d])[.)]?$")
_LEADING_LETTER = re.compile(r"^\(?([A-D])[.)]\s")  # "B. Indian", not "A good question"
_KEYWORD = re.compile(r"\b(?:answer|total|result)\b|####", re.I)
_NUMBER = re.compile(r"(?<![\w)])-?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?")


def _letter(text: str) -> str | None:
    text = text.replace("*", "").strip()
    explicit = _EXPLICIT_LETTER.findall(text)
    if explicit:
        return explicit[-1].upper()
    m = _ONLY_LETTER.match(text) or _LEADING_LETTER.match(text)
    return m.group(1).upper() if m else None


def _number(text: str) -> float | None:
    """The first number after the last "answer", "total", "result" or "####"; else the last one."""
    keywords = list(_KEYWORD.finditer(text))
    if keywords:
        after = _NUMBER.findall(text[keywords[-1].end() :])
        if after:
            return float(after[0].replace(",", ""))
    found = _NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None


def judge(answer: str, expected: str, source: str) -> bool:
    if source == "mmlu":
        return _letter(answer) == expected.upper()
    got = _number(answer)
    return got is not None and abs(got - float(expected)) < 1e-6


def needs_strong(cheap_ok: bool, strong_ok: bool) -> bool:
    return strong_ok and not cheap_ok


async def _answer(gateway: Gateway, question: dict[str, Any], model: str) -> str:
    request = ChatCompletionRequest(
        model=model,
        messages=messages(question),
        metadata={"expected": question["expected"], "difficulty": question["difficulty"]},
    )
    result = await gateway.handle(request, None)
    return result.response.text


async def _label(
    questions: list[dict[str, Any]], gateway: Gateway, cheap: str, strong: str
) -> list[dict[str, Any]]:
    rows = []
    for q in questions:
        cheap_ok = judge(await _answer(gateway, q, cheap), q["expected"], q["source"])
        strong_ok = judge(await _answer(gateway, q, strong), q["expected"], q["source"])
        rows.append(
            {
                "id": q["id"],
                "group": q["id"],
                "source": q["source"],
                "subject": q["subject"],
                "difficulty": q["difficulty"],
                "expected": q["expected"],
                "messages": messages(q),
                "cheap_correct": cheap_ok,
                "strong_correct": strong_ok,
                "needs_strong": "true" if needs_strong(cheap_ok, strong_ok) else "false",
            }
        )
    return rows


def label(
    questions: list[dict[str, Any]],
    config_path: str,
    cheap: str = "small",
    strong: str = "large",
) -> list[dict[str, Any]]:
    """Label the `router` split of `questions` with the config's models; no cache, no limits."""
    cfg = load_config(
        config_path,
        {"cache": {"exact": False, "semantic": None}, "limits": {"require_key": False, "keys": []}},
    )
    cfg.usage = StageSpec(impl="none")
    gateway = Gateway(cfg)
    pool = [q for q in questions if q["split"] == "router"]
    return asyncio.run(_label(pool, gateway, cheap, strong))


def stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per difficulty: cheap accuracy, strong accuracy and the needs_strong share."""
    out = {}
    for difficulty in sorted({r["difficulty"] for r in rows}):
        part = [r for r in rows if r["difficulty"] == difficulty]
        n = len(part)
        labels = Counter(r["needs_strong"] for r in part)
        out[difficulty] = {
            "n": n,
            "cheap_accuracy": sum(r["cheap_correct"] for r in part) / n,
            "strong_accuracy": sum(r["strong_correct"] for r in part) / n,
            "needs_strong_share": labels["true"] / n,
        }
    return out
