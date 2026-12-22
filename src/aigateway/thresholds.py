"""Choose the classifier router's threshold on the router's own held-out split, never on replay.

The routing set already records whether the cheap and the strong model answered each question
correctly, so the quality of any routing decision on it can be computed without calling a model.
"""

from __future__ import annotations

from typing import Any

from gatewaykit.classifier import LogisticModel, line_text, split_by_group


def quantile_thresholds(scores: list[float], points: int = 21) -> list[float]:
    """`points` thresholds from all of `scores` to none going to strong, evenly by share.

    Quantiles rather than a fixed grid, because the classifier's probabilities bunch up.
    """
    if not scores:
        raise ValueError("no scores to take thresholds from")
    ordered = sorted(scores)
    n = len(ordered)
    out = []
    for i in range(points):
        k = round(i * n / (points - 1))  # k lowest scores go to cheap
        out.append(ordered[k] if k < n else ordered[-1] + 1e-9)
    return sorted(set(out))


def held_out_scores(
    model: LogisticModel, routing: list[dict[str, Any]]
) -> list[tuple[float, dict[str, Any]]]:
    """(P(strong), row) for the rows `router train` held out, rebuilt from the model's meta."""
    _, held_out = split_by_group(routing, model.meta["test_share"], model.meta["seed"])
    if not held_out:
        raise ValueError("the model's split leaves no held-out rows")
    return [(model.probability(line_text(r)), r) for r in held_out]


def validation_curve(
    model: LogisticModel,
    routing: list[dict[str, Any]],
    thresholds: list[float] | None = None,
) -> list[dict[str, float]]:
    """Strong share and quality per threshold on the split `router train` held out."""
    scored = held_out_scores(model, routing)
    held_out = [r for _, r in scored]
    if thresholds is None:
        thresholds = quantile_thresholds([p for p, _ in scored])
    strong_quality = sum(r["strong_correct"] for r in held_out) / len(held_out)
    curve = []
    for t in thresholds:
        to_strong = [p >= t for p, _ in scored]
        correct = sum(
            r["strong_correct"] if s else r["cheap_correct"]
            for s, (_, r) in zip(to_strong, scored, strict=True)
        )
        quality = correct / len(held_out)
        curve.append(
            {
                "threshold": t,
                "strong_share": sum(to_strong) / len(held_out),
                "quality": quality,
                "quality_vs_strong": quality / strong_quality if strong_quality else 0.0,
            }
        )
    return curve


def pick_threshold(curve: list[dict[str, float]], target: float) -> dict[str, float]:
    """The point with the lowest strong share whose quality reaches `target` x always-strong."""
    good = [p for p in curve if p["quality_vs_strong"] >= target]
    if not good:
        raise ValueError(f"no threshold reaches {target:.0%} of always-strong quality")
    return min(good, key=lambda p: (p["strong_share"], -p["threshold"]))
