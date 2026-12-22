"""Router cost-quality curve on the replay traffic, without cache, plus a static SVG plot.

Thresholds come from the router's held-out validation split (quantiles of its scores), never from
the replay traffic. Reference points: always-cheap, always-strong and the oracle that routes on the
difficulty label itself.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from gatewaykit.classifier import LogisticModel
from gatewaykit.config import load_config
from gatewaykit.replay import replay, summarize

from aigateway.thresholds import held_out_scores, quantile_thresholds

NO_CACHE = {"cache": {"exact": False, "semantic": None}}
SERIES_COLORS = ("#257de0", "#f47230")  # categorical slots 1 and 2 of the default palette
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def point(config: str, traffic: list[dict[str, Any]], overrides: dict[str, Any]) -> dict:
    """Cost, quality and strong share of one config on `traffic`, cache off."""
    cfg = load_config(config, {**NO_CACHE, **overrides})
    s = summarize(replay(cfg, traffic)[0], {"large"})
    return {"cost_usd": s["cost_usd"], "quality": s["quality"], "strong_share": s["strong_share"]}


def model_thresholds(model_path: str, routing: list[dict[str, Any]], points: int) -> list[float]:
    scores = held_out_scores(LogisticModel.load(model_path), routing)
    return quantile_thresholds([p for p, _ in scores], points)


def build_curve(
    traffic: list[dict[str, Any]],
    routing: list[dict[str, Any]],
    routers: dict[str, str],
    config: str = "configs/base.yaml",
    points: int = 11,
) -> list[dict[str, Any]]:
    """One row per (series, threshold); cost is relative to the always-strong row."""
    rows = []
    for name, model in (("always-strong", "large"), ("always-cheap", "small")):
        rows.append({"series": name, "threshold": None, **point(config, traffic, _static(model))})
    oracle = {"router": {"impl": "oracle_label", "cheap": "small", "strong": "large"}}
    rows.append(
        {
            "series": "oracle (difficulty label)",
            "threshold": None,
            **point(config, traffic, oracle),
        }
    )
    for name, path in routers.items():
        for t in model_thresholds(path, routing, points):
            router = {"impl": "classifier", "path": path, "cheap": "small", "strong": "large"}
            router["threshold"] = min(max(t, 1e-9), 1 - 1e-9)  # the config needs 0 < t < 1
            overrides = {"router": router}
            rows.append(
                {
                    "series": name,
                    "threshold": router["threshold"],
                    **point(config, traffic, overrides),
                }
            )
    strong = strong_row(rows)
    for row in rows:
        row["cost_vs_strong"] = row["cost_usd"] / strong["cost_usd"]
        row["quality_vs_strong"] = row["quality"] / strong["quality"]
    return rows


def strong_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return next(r for r in rows if r["series"] == "always-strong")


def _static(model: str) -> dict[str, Any]:
    return {"router": {"impl": "static", "model": model}}


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "series",
        "threshold",
        "strong_share",
        "cost_usd",
        "cost_vs_strong",
        "quality",
        "quality_vs_strong",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| series | threshold | sent to strong | cost vs always-strong | quality | quality vs always-strong |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        t = "-" if r["threshold"] is None else f"{r['threshold']:.4f}"
        share = "n/a" if r["strong_share"] is None else f"{r['strong_share']:.1%}"
        lines.append(
            f"| {r['series']} | {t} | {share} | {r['cost_vs_strong']:.1%} | "
            f"{r['quality']:.1%} | {r['quality_vs_strong']:.1%} |"
        )
    return "\n".join(lines) + "\n"


def svg(rows: list[dict[str, Any]], title: str, chosen: dict[str, float] | None = None) -> str:
    """Quality vs cost, both relative to always-strong. Static: direct labels, no hover layer."""
    w, h, left, right, top, bottom = 720, 440, 64, 200, 48, 56
    pw, ph = w - left - right, h - top - bottom
    y_lo = min(0.5, min(r["quality_vs_strong"] for r in rows) - 0.02)
    y_hi = max(1.02, max(r["quality_vs_strong"] for r in rows) + 0.01)

    def x(v: float) -> float:
        return left + v * pw / 1.05

    def y(v: float) -> float:
        return top + (y_hi - v) / (y_hi - y_lo) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{left}" y="24" font-size="15" font-weight="600" fill="{INK}">{title}</text>',
    ]
    for i in range(0, 11, 2):
        v = i / 10
        out.append(
            f'<line x1="{x(v):.1f}" y1="{top}" x2="{x(v):.1f}" y2="{top + ph}" stroke="{GRID}"/>'
        )
        out.append(
            f'<text x="{x(v):.1f}" y="{top + ph + 18}" fill="{MUTED}" text-anchor="middle">{v:.0%}</text>'
        )
    step = 0.05 if y_hi - y_lo <= 0.6 else 0.1
    v = round(y_lo / step) * step
    while v <= y_hi + 1e-9:
        if v >= y_lo:
            out.append(
                f'<line x1="{left}" y1="{y(v):.1f}" x2="{left + pw}" y2="{y(v):.1f}" stroke="{GRID}"/>'
            )
            out.append(
                f'<text x="{left - 8}" y="{y(v) + 4:.1f}" fill="{MUTED}" text-anchor="end">{v:.0%}</text>'
            )
        v += step
    out.append(
        f'<text x="{left + pw / 2}" y="{h - 14}" fill="{MUTED}" text-anchor="middle">'
        "cost vs always-strong</text>"
    )
    out.append(
        f'<text transform="translate(16 {top + ph / 2}) rotate(-90)" fill="{MUTED}" '
        'text-anchor="middle">quality proxy vs always-strong</text>'
    )
    series = [
        s
        for s in dict.fromkeys(r["series"] for r in rows)
        if not s.startswith(("always", "oracle"))
    ]
    for color, name in zip(SERIES_COLORS, series, strict=False):
        pts = sorted(
            (r["cost_vs_strong"], r["quality_vs_strong"]) for r in rows if r["series"] == name
        )
        path = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in pts)
        out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        for a, b in pts:
            out.append(
                f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="2"/>'
            )
        a, b = pts[len(pts) // 2]
        out.append(f'<text x="{left + pw + 12}" y="{y(b) + 4:.1f}" fill="{INK}">{name}</text>')
        out.append(
            f'<line x1="{left + pw + 2}" y1="{y(b):.1f}" x2="{left + pw + 10}" y2="{y(b):.1f}" stroke="{color}" stroke-width="2"/>'
        )
    for r in rows:
        if r["series"].startswith(("always", "oracle")):
            cx, cy = x(r["cost_vs_strong"]), y(r["quality_vs_strong"])
            out.append(
                f'<rect x="{cx - 4:.1f}" y="{cy - 4:.1f}" width="8" height="8" fill="{INK}" stroke="#ffffff" stroke-width="2"/>'
            )
            # always-cheap sits bottom-left with room on its right; the others label to their left.
            anchor, dx = ("start", 8) if r["series"] == "always-cheap" else ("end", -8)
            out.append(
                f'<text x="{cx + dx:.1f}" y="{cy - 8:.1f}" fill="{INK}" text-anchor="{anchor}">{r["series"]}</text>'
            )
    if chosen is not None:
        cx, cy = x(chosen["cost_vs_strong"]), y(chosen["quality_vs_strong"])
        out.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="none" stroke="{INK}" stroke-width="1.5"/>'
        )
        out.append(
            f'<text x="{cx - 12:.1f}" y="{cy - 12:.1f}" fill="{INK}" text-anchor="end">{chosen["label"]}</text>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"
