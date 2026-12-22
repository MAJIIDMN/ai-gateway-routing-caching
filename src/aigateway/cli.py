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
