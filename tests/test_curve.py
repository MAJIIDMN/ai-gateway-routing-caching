from gatewaykit.classifier import train

from aigateway import curve, labeling
from aigateway.data import load_jsonl
from aigateway.traffic import build_traffic


def test_curve_runs_from_cheap_to_strong_and_writes_an_svg(tmp_path):
    questions = load_jsonl("data/sample/questions.jsonl")
    routing = labeling.label(questions, "configs/base.yaml")
    model = tmp_path / "m.json"
    train(
        routing, label_field="needs_strong", positive="true", meta={"test_share": 0.3, "seed": 0}
    ).save(model)
    traffic = build_traffic(questions, n=120)
    rows = curve.build_curve(traffic, routing, {"judge": str(model)}, points=5)
    assert rows[0]["series"] == "always-strong" and rows[0]["cost_vs_strong"] == 1.0
    learned = [r for r in rows if r["series"] == "judge"]
    shares = [r["strong_share"] for r in learned]
    assert shares == sorted(shares, reverse=True)  # higher threshold -> fewer strong calls
    costs = [r["cost_usd"] for r in learned]
    assert costs == sorted(costs, reverse=True)
    image = curve.svg(rows, "t", {"cost_vs_strong": 0.5, "quality_vs_strong": 0.9, "label": "x"})
    assert image.startswith("<svg") and "judge" in image and "always-cheap" in image
    curve.write_csv(rows, tmp_path / "c.csv")
    assert (tmp_path / "c.csv").read_text().startswith("series,threshold")


def test_curve_command_rejects_a_router_without_a_path():
    from typer.testing import CliRunner

    from aigateway.cli import app

    result = CliRunner().invoke(app, ["curve", "--router", "judge"])
    assert result.exit_code != 0
    assert "name=path" in result.output
