from collections import Counter

from aigateway.data import load_jsonl
from aigateway.traffic import build_traffic

QUESTIONS = load_jsonl("data/sample/questions.jsonl")


def test_traffic_is_deterministic_for_a_seed():
    assert build_traffic(QUESTIONS, n=300, seed=3) == build_traffic(QUESTIONS, n=300, seed=3)
    assert build_traffic(QUESTIONS, n=300, seed=3) != build_traffic(QUESTIONS, n=300, seed=4)


def test_traffic_uses_replay_questions_only():
    router_ids = {q["id"] for q in QUESTIONS if q["split"] == "router"}
    lines = build_traffic(QUESTIONS, n=500)
    assert not router_ids & {line["group"] for line in lines}


def test_traffic_has_repeats_paraphrases_and_three_tenants():
    lines = build_traffic(QUESTIONS, n=500)
    groups = Counter(line["group"] for line in lines)
    assert groups.most_common(1)[0][1] > 20
    variants = Counter(line["variant"] for line in lines)
    assert variants[0] > variants[1] + variants[2] > 50
    assert len({line["api_key"] for line in lines}) == 3
    times = [line["t"] for line in lines]
    assert times == sorted(times)


def test_traffic_lines_have_the_fields_gatewaykit_replay_reads():
    line = build_traffic(QUESTIONS, n=1)[0]
    for field in ("id", "t", "api_key", "group", "difficulty", "expected", "messages"):
        assert field in line
