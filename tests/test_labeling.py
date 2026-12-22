from aigateway import labeling
from aigateway.data import load_jsonl


def test_judge_reads_a_letter_from_common_answer_shapes():
    for answer in ["B", "b", "B.", "(B)", "Answer: B", "The answer is B) 2"]:
        assert labeling.judge(answer, "B", "mmlu"), answer
    assert not labeling.judge("C", "B", "mmlu")
    assert not labeling.judge("unsure (small)", "B", "mmlu")


def test_judge_prefers_an_explicit_answer_over_a_leading_letter():
    assert labeling.judge("A good question; the answer is C", "C", "mmlu")
    assert labeling.judge("a) is wrong, answer is C", "C", "mmlu")
    assert labeling.judge("Option (a) fails, so the answer is C", "C", "mmlu")
    assert labeling.judge("The answer is: C", "C", "mmlu")
    assert labeling.judge("Answer: **C**", "C", "mmlu")
    assert labeling.judge("**C**", "C", "mmlu")
    assert labeling.judge("Correct option: C", "C", "mmlu")
    assert labeling.judge("B. Indian", "B", "mmlu")
    assert not labeling.judge("A good question.", "A", "mmlu")


def test_judge_prefers_the_number_after_answer_or_total():
    assert labeling.judge("The answer is 42 (in 2 steps)", "42", "gsm8k")
    assert labeling.judge("Total: 18. Check: 18 = 9*2", "18", "gsm8k")
    assert labeling.judge("#### 1,250", "1250", "gsm8k")
    assert labeling.judge("5-3", "3", "gsm8k")
    assert labeling.judge("It drops to -4 degrees", "-4", "gsm8k")


def test_judge_compares_the_last_number_for_word_problems():
    assert labeling.judge("1250", "1250", "gsm8k")
    assert labeling.judge("So she pays $1,250.00 in total.", "1250", "gsm8k")
    assert labeling.judge("705.60", "705.6", "gsm8k")
    assert not labeling.judge("12 then 13", "12", "gsm8k")
    assert not labeling.judge("unsure (large)", "12", "gsm8k")


def test_needs_strong_means_cheap_wrong_and_strong_right():
    assert labeling.needs_strong(cheap_ok=False, strong_ok=True)
    assert not labeling.needs_strong(cheap_ok=True, strong_ok=True)
    assert not labeling.needs_strong(cheap_ok=False, strong_ok=False)
    assert not labeling.needs_strong(cheap_ok=True, strong_ok=False)


def test_label_uses_router_questions_only_and_writes_traffic_fields():
    questions = load_jsonl("data/sample/questions.jsonl")
    rows = labeling.label(questions, "configs/base.yaml")
    router_ids = {q["id"] for q in questions if q["split"] == "router"}
    assert {r["id"] for r in rows} == router_ids
    row = rows[0]
    for field in ("group", "messages", "expected", "difficulty", "needs_strong"):
        assert field in row
    assert row["needs_strong"] in {"true", "false"}
    hard = [r for r in rows if r["difficulty"] == "hard"]
    easy = [r for r in rows if r["difficulty"] == "easy"]
    share = lambda rs: sum(r["needs_strong"] == "true" for r in rs) / len(rs)  # noqa: E731
    assert share(hard) > share(easy)
