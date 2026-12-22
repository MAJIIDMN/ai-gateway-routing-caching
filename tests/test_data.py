import json

import httpx
import pytest

from aigateway import data

MMLU_ROW = {
    "question": "Find the degree of the field extension Q(sqrt(2)) over Q.",
    "subject": "abstract_algebra",
    "choices": ["0", "2", "1", "3"],
    "answer": 1,
}
GSM_ROW = {
    "question": "Tom has 3 apples and buys 4 more. How many apples does he have?",
    "answer": "Tom has 3 + 4 = <<3+4=7>>7 apples.\n#### 7",
}


def test_mmlu_row_becomes_a_lettered_prompt_with_a_gold_letter():
    q = data.normalize_mmlu(MMLU_ROW, 5)
    assert q["id"] == "mmlu-abstract_algebra-5"
    assert q["expected"] == "B"
    assert q["source"] == "mmlu"
    assert "A. 0\nB. 2\nC. 1\nD. 3" in q["question"]
    assert q["question"].startswith(MMLU_ROW["question"])


def test_mmlu_difficulty_follows_the_subject_tier():
    assert data.normalize_mmlu(MMLU_ROW, 0)["difficulty"] == "hard"
    easy = {**MMLU_ROW, "subject": "high_school_geography"}
    assert data.normalize_mmlu(easy, 0)["difficulty"] == "easy"
    with pytest.raises(ValueError, match="no difficulty tier"):
        data.normalize_mmlu({**MMLU_ROW, "subject": "astronomy"}, 0)


def test_gsm8k_gold_is_the_final_number_and_steps_set_difficulty():
    q = data.normalize_gsm8k(GSM_ROW, 3)
    assert (q["id"], q["expected"], q["difficulty"], q["steps"]) == ("gsm8k-3", "7", "easy", 1)
    long = {"question": "x", "answer": "<<a>> <<b>> <<c>> <<d>>\n#### 1,250"}
    q = data.normalize_gsm8k(long, 4)
    assert (q["expected"], q["difficulty"], q["steps"]) == ("1250", "hard", 4)


def test_split_is_stable_and_roughly_follows_the_share():
    ids = [f"q{i}" for i in range(2000)]
    first = [data.assign_split(i, seed=0, replay_share=0.4) for i in ids]
    assert first == [data.assign_split(i, seed=0, replay_share=0.4) for i in ids]
    share = first.count("replay") / len(ids)
    assert 0.36 < share < 0.44
    assert set(first) == {"router", "replay"}


def test_fetch_rows_pages_through_the_datasets_server():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        length = int(request.url.params["length"])
        calls.append((offset, length))
        rows = [{"row_idx": i, "row": {"n": i}} for i in range(offset, min(offset + length, 150))]
        return httpx.Response(200, json={"rows": rows, "num_rows_total": 150})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    rows = data.fetch_rows(client, "x/y", "default", "test", limit=130)
    assert [r["n"] for r in rows] == list(range(130))
    assert calls == [(0, 100), (100, 30)]


def test_build_questions_reads_raw_files_and_labels_splits(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "mmlu.jsonl").write_text(json.dumps({**MMLU_ROW, "row_idx": 0}) + "\n")
    (raw / "gsm8k.jsonl").write_text(json.dumps({**GSM_ROW, "row_idx": 0}) + "\n")
    questions = data.build_questions(raw, seed=0, replay_share=0.4)
    assert {q["source"] for q in questions} == {"mmlu", "gsm8k"}
    assert all(q["split"] in {"router", "replay"} for q in questions)


def test_committed_sample_has_both_sources_difficulties_and_splits():
    sample = data.load_jsonl("data/sample/questions.jsonl")
    assert len(sample) >= 60
    assert {q["source"] for q in sample} == {"mmlu", "gsm8k"}
    assert {q["difficulty"] for q in sample} == {"easy", "hard"}
    assert {q["split"] for q in sample} == {"router", "replay"}
    assert len({q["id"] for q in sample}) == len(sample)


def test_router_split_still_leaves_test_lines_for_the_router_trainer():
    from gatewaykit.classifier import split_by_group

    ids = [{"id": f"q{i}"} for i in range(1000)]
    router = [q for q in ids if data.assign_split(q["id"], seed=0, replay_share=0.4) == "router"]
    train, test = split_by_group(router, test_share=0.3, seed=0)
    assert 0.25 < len(test) / len(router) < 0.35
