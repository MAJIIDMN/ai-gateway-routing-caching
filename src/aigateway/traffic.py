"""Replay traffic from held-out questions, in gatewaykit's traffic format.

Popularity follows a Zipf law so some questions repeat (the cache's work), part of the repeats use a
paraphrased wrapper (the semantic cache's work), and three tenants share the stream (team-c at a tenth
of the traffic). Only `replay`-split questions are used, so the router never saw these prompts.
"""

from __future__ import annotations

import random
from typing import Any

from aigateway.prompts import WRAPPERS, messages

TENANTS = (("demo-key-team-a", 0.45), ("demo-key-team-b", 0.45), ("demo-key-team-c", 0.10))


def build_traffic(
    questions: list[dict[str, Any]],
    n: int = 5000,
    seed: int = 7,
    zipf_s: float = 1.1,
    paraphrase_share: float = 0.3,
    rate_per_s: float = 5.0,
) -> list[dict[str, Any]]:
    pool = [q for q in questions if q["split"] == "replay"]
    if not pool:
        raise ValueError("no replay-split questions")
    rng = random.Random(seed)
    rng.shuffle(pool)  # popularity rank must not follow subject or file order
    weights = [1 / (rank**zipf_s) for rank in range(1, len(pool) + 1)]
    keys, key_weights = zip(*TENANTS, strict=True)
    t = 0.0
    lines = []
    for i, q in enumerate(rng.choices(pool, weights=weights, k=n)):
        t += rng.expovariate(rate_per_s)
        wrappers = len(WRAPPERS[q["source"]])
        variant = rng.randrange(1, wrappers) if rng.random() < paraphrase_share else 0
        lines.append(
            {
                "id": f"r{i:05d}",
                "t": round(t, 3),
                "api_key": rng.choices(keys, weights=key_weights)[0],
                "group": q["id"],
                "source": q["source"],
                "difficulty": q["difficulty"],
                "expected": q["expected"],
                "variant": variant,
                "messages": messages(q, variant),
            }
        )
    return lines
