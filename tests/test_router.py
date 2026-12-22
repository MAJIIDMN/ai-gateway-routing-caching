import asyncio

import pytest
from gatewaykit.classifier import train
from gatewaykit.config import load_config
from gatewaykit.core.schemas import ChatCompletionRequest
from gatewaykit.gateway import Gateway

from aigateway import labeling, thresholds
from aigateway.data import load_jsonl


@pytest.fixture(scope="module")
def routing():
    questions = load_jsonl("data/sample/questions.jsonl")
    for q in questions:
        q["split"] = "router"  # use all 64 sample questions as routing data
    return labeling.label(questions, "configs/base.yaml")


@pytest.fixture(scope="module")
def model(routing, tmp_path_factory):
    path = tmp_path_factory.mktemp("router") / "classifier.json"
    meta = {"test_share": 0.3, "seed": 0}
    trained = train(routing, label_field="needs_strong", positive="true", meta=meta)
    trained.save(path)
    return path


def test_router_config_routes_with_a_trained_model(model):
    cfg = load_config(
        "configs/router.yaml",
        {"router": {"path": str(model), "threshold": 0.01}, "usage": {"impl": "memory"}},
    )
    gateway = Gateway(cfg)
    request = ChatCompletionRequest(
        model="auto",
        messages=[{"role": "user", "content": "What is 1 + 1?"}],
        metadata={"expected": "2", "difficulty": "easy"},
    )
    result = asyncio.run(gateway.handle(request, "demo-key-team-a"))
    assert result.record.model == "large"  # threshold 0.01 sends everything to strong


def test_validation_curve_spans_cheap_to_strong(routing, model):
    from gatewaykit.classifier import LogisticModel

    curve = thresholds.validation_curve(LogisticModel.load(model), routing, (0.0001, 0.9999))
    assert curve[0]["strong_share"] == 1.0
    assert curve[-1]["strong_share"] == 0.0
    assert curve[0]["quality_vs_strong"] == pytest.approx(1.0)


def test_pick_threshold_takes_the_cheapest_point_that_meets_the_target():
    curve = [
        {"threshold": 0.2, "strong_share": 0.8, "quality_vs_strong": 0.99},
        {"threshold": 0.4, "strong_share": 0.5, "quality_vs_strong": 0.97},
        {"threshold": 0.6, "strong_share": 0.2, "quality_vs_strong": 0.90},
    ]
    assert thresholds.pick_threshold(curve, 0.95)["threshold"] == 0.4
    with pytest.raises(ValueError, match="no threshold"):
        thresholds.pick_threshold(curve, 0.999)


def test_quantile_thresholds_cover_all_to_none():
    ts = thresholds.quantile_thresholds([0.1, 0.2, 0.3, 0.4], points=5)
    assert ts[0] == 0.1 and ts[-1] > 0.4
