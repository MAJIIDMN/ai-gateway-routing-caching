"""Questions for routing and replay: a slice of MMLU and GSM8K with a difficulty label.

Both datasets are MIT licensed and fetched as JSON from the Hugging Face datasets-server, so no
`datasets` or `pyarrow` install is needed. The difficulty label is a documented rule, not a
measurement: MMLU by subject tier, GSM8K by the number of calculator steps in the reference solution.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx

ROWS_URL = "https://datasets-server.huggingface.co/rows"
PAGE = 100

# Tiers follow the per-subject pattern in the MMLU paper (Hendrycks et al., 2021): small models do
# far worse on math, formal logic and college science than on social science and geography.
MMLU_EASY = (
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_psychology",
    "management",
    "marketing",
    "sociology",
    "us_foreign_policy",
    "world_religions",
)
MMLU_HARD = (
    "abstract_algebra",
    "college_chemistry",
    "college_mathematics",
    "college_physics",
    "econometrics",
    "formal_logic",
    "high_school_statistics",
    "machine_learning",
)
GSM8K_HARD_STEPS = 4
LETTERS = "ABCD"

_STEP = re.compile(r"<<")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fetch_rows(
    client: httpx.Client, dataset: str, config: str, split: str, limit: int
) -> list[dict[str, Any]]:
    """Up to `limit` rows, 100 per request; each row keeps its `row_idx`."""
    rows: list[dict[str, Any]] = []
    while len(rows) < limit:
        params = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": len(rows),
            "length": min(PAGE, limit - len(rows)),
        }
        response = client.get(ROWS_URL, params=params)
        response.raise_for_status()
        page = response.json()["rows"]
        rows += [{**item["row"], "row_idx": item["row_idx"]} for item in page]
        if len(page) < params["length"]:
            break
    return rows


def fetch_all(out_dir: str | Path, per_subject: int = 100, gsm8k: int = 800) -> dict[str, int]:
    out_dir = Path(out_dir)
    with httpx.Client(timeout=60) as client:
        mmlu = []
        for subject in (*MMLU_EASY, *MMLU_HARD):
            mmlu += fetch_rows(client, "cais/mmlu", subject, "test", per_subject)
        gsm = fetch_rows(client, "openai/gsm8k", "main", "test", gsm8k)
    write_jsonl(mmlu, out_dir / "mmlu.jsonl")
    write_jsonl(gsm, out_dir / "gsm8k.jsonl")
    return {"mmlu": len(mmlu), "gsm8k": len(gsm)}


def normalize_mmlu(row: dict[str, Any], idx: int) -> dict[str, Any]:
    subject = row["subject"]
    if subject in MMLU_EASY:
        difficulty = "easy"
    elif subject in MMLU_HARD:
        difficulty = "hard"
    else:
        raise ValueError(f"subject {subject!r} has no difficulty tier")
    options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(row["choices"]))
    return {
        "id": f"mmlu-{subject}-{idx}",
        "source": "mmlu",
        "subject": subject,
        "difficulty": difficulty,
        "question": f"{row['question'].strip()}\n\n{options}",
        "expected": LETTERS[row["answer"]],
    }


def normalize_gsm8k(row: dict[str, Any], idx: int) -> dict[str, Any]:
    solution, _, final = row["answer"].rpartition("####")
    steps = len(_STEP.findall(solution))
    return {
        "id": f"gsm8k-{idx}",
        "source": "gsm8k",
        "subject": "grade_school_math",
        "difficulty": "hard" if steps >= GSM8K_HARD_STEPS else "easy",
        "steps": steps,
        "question": row["question"].strip(),
        "expected": final.strip().replace(",", ""),
    }


def assign_split(question_id: str, seed: int, replay_share: float) -> str:
    """`replay` questions are never used to train the router; the split is a stable hash.

    The salt keeps it independent of gatewaykit's own train/test hash over the same ids.
    """
    digest = hashlib.sha256(f"aigateway-replay\x1f{seed}\x1f{question_id}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    return "replay" if u < replay_share else "router"


def build_questions(
    raw_dir: str | Path, seed: int = 0, replay_share: float = 0.4
) -> list[dict[str, Any]]:
    raw_dir = Path(raw_dir)
    questions = [normalize_mmlu(r, r["row_idx"]) for r in load_jsonl(raw_dir / "mmlu.jsonl")]
    questions += [normalize_gsm8k(r, r["row_idx"]) for r in load_jsonl(raw_dir / "gsm8k.jsonl")]
    for q in questions:
        q["split"] = assign_split(q["id"], seed, replay_share)
    return questions
