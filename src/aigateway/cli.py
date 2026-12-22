"""`aigateway` command line: build the routing data and replay traffic, and evaluate routers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


@app.command()
def fetch(
    out_dir: Annotated[Path, typer.Option(help="Where the raw JSONL goes (git-ignored).")] = Path(
        "data/raw"
    ),
    per_subject: Annotated[int, typer.Option(help="MMLU test rows per subject.")] = 100,
    gsm8k: Annotated[int, typer.Option(help="GSM8K test rows.")] = 800,
) -> None:
    """Download the MMLU and GSM8K slices from the Hugging Face datasets-server."""
    from aigateway.data import fetch_all

    counts = fetch_all(out_dir, per_subject=per_subject, gsm8k=gsm8k)
    typer.echo(f"wrote {out_dir}: {counts['mmlu']} MMLU rows, {counts['gsm8k']} GSM8K rows")


@app.command()
def questions(
    raw_dir: Annotated[Path, typer.Option(help="Output of `aigateway fetch`.")] = Path("data/raw"),
    out: Annotated[Path, typer.Option(help="Normalized questions JSONL.")] = Path(
        "data/processed/questions.jsonl"
    ),
    seed: Annotated[int, typer.Option(help="Seed of the router/replay split.")] = 0,
    replay_share: Annotated[
        float, typer.Option(help="Share of questions held out for replay.")
    ] = 0.4,
) -> None:
    """Normalize raw rows into questions with a gold answer, difficulty and split."""
    from aigateway.data import build_questions, write_jsonl

    rows = build_questions(raw_dir, seed=seed, replay_share=replay_share)
    write_jsonl(rows, out)
    counts = Counter((q["split"], q["source"], q["difficulty"]) for q in rows)
    for key in sorted(counts):
        typer.echo(f"  {' / '.join(key):<28} {counts[key]}")
    typer.echo(f"wrote {out} ({len(rows)} questions)")


@app.command()
def label(
    questions_path: Annotated[Path, typer.Option("--questions", help="Questions JSONL.")] = Path(
        "data/processed/questions.jsonl"
    ),
    config: Annotated[Path, typer.Option("--config", "-c", help="Gateway config.")] = Path(
        "configs/base.yaml"
    ),
    out: Annotated[Path, typer.Option(help="Labelled routing set JSONL.")] = Path(
        "data/processed/routing.jsonl"
    ),
) -> None:
    """Answer each router-split question with the cheap and strong model; label needs_strong."""
    from aigateway import labeling
    from aigateway.data import load_jsonl, write_jsonl

    rows = labeling.label(load_jsonl(questions_path), str(config))
    write_jsonl(rows, out)
    typer.echo("| difficulty | n | cheap accuracy | strong accuracy | needs_strong |")
    typer.echo("|---|---|---|---|---|")
    for difficulty, s in labeling.stats(rows).items():
        typer.echo(
            f"| {difficulty} | {s['n']} | {s['cheap_accuracy']:.1%} | "
            f"{s['strong_accuracy']:.1%} | {s['needs_strong_share']:.1%} |"
        )
    typer.echo(f"wrote {out} ({len(rows)} router-split questions)")


@app.command()
def threshold(
    routing_path: Annotated[Path, typer.Option("--routing", help="Labelled routing set.")] = Path(
        "data/processed/routing.jsonl"
    ),
    model: Annotated[Path, typer.Option(help="Model from `gatewaykit router train`.")] = Path(
        "runs/router/classifier.json"
    ),
    target: Annotated[float, typer.Option(help="Quality to keep, as a share of strong.")] = 0.97,
) -> None:
    """Print the validation cost-quality curve and the threshold that meets TARGET."""
    from gatewaykit.classifier import LogisticModel

    from aigateway.data import load_jsonl
    from aigateway.thresholds import pick_threshold, validation_curve

    curve = validation_curve(LogisticModel.load(model), load_jsonl(routing_path))
    typer.echo("| threshold | sent to strong | quality | vs always-strong |")
    typer.echo("|---|---|---|---|")
    for p in curve:
        typer.echo(
            f"| {p['threshold']:.4f} | {p['strong_share']:.1%} | {p['quality']:.1%} | "
            f"{p['quality_vs_strong']:.1%} |"
        )
    best = pick_threshold(curve, target)
    typer.echo(
        f"threshold {best['threshold']:.4f}: {best['strong_share']:.1%} to strong, "
        f"{best['quality_vs_strong']:.1%} of always-strong quality (target {target:.0%})"
    )


@app.command()
def traffic(
    questions_path: Annotated[Path, typer.Option("--questions", help="Questions JSONL.")] = Path(
        "data/processed/questions.jsonl"
    ),
    out: Annotated[Path, typer.Option(help="Traffic JSONL.")] = Path(
        "data/processed/traffic.jsonl"
    ),
    n: Annotated[int, typer.Option("-n", help="Requests.")] = 5000,
    seed: Annotated[int, typer.Option(help="Seed.")] = 7,
) -> None:
    """Build replay traffic from the replay-split questions."""
    from aigateway.data import load_jsonl, write_jsonl
    from aigateway.traffic import build_traffic

    lines = build_traffic(load_jsonl(questions_path), n=n, seed=seed)
    write_jsonl(lines, out)
    unique = len({line["group"] for line in lines})
    paraphrased = sum(line["variant"] > 0 for line in lines)
    hard = sum(line["difficulty"] == "hard" for line in lines)
    typer.echo(
        f"wrote {out}: {len(lines)} requests, {unique} distinct questions, "
        f"{paraphrased} paraphrased, {hard} hard, {lines[-1]['t']:.0f} s of traffic"
    )
