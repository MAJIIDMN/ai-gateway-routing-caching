import asyncio

from gatewaykit.config import load_config
from gatewaykit.core.registry import ROUTERS
from gatewaykit.core.schemas import ChatCompletionRequest
from gatewaykit.gateway import Gateway


def _gateway(path="configs/base.yaml", **overrides):
    return Gateway(load_config(path, {"usage": {"impl": "memory"}, **overrides}))


def _ask(gateway, text, **metadata):
    request = ChatCompletionRequest(
        model="auto", messages=[{"role": "user", "content": text}], metadata=metadata
    )
    return asyncio.run(gateway.handle(request, "demo-key-team-a"))


def test_base_config_loads_plugin_and_builds_a_gateway():
    gateway = _gateway()
    assert "oracle_label" in ROUTERS.names()
    assert set(gateway.providers) == {"cheap", "strong", "backup"}
    result = _ask(gateway, "What is 2 + 2?", expected="4", difficulty="easy")
    assert result.record.model == "small"
    assert result.record.cost_usd > 0


def test_oracle_router_sends_hard_labels_to_the_strong_model():
    gateway = _gateway(router={"impl": "oracle_label", "cheap": "small", "strong": "large"})
    assert _ask(gateway, "Q1", expected="A", difficulty="hard").record.model == "large"
    assert _ask(gateway, "Q2", expected="A", difficulty="easy").record.model == "small"


def test_configs_that_use_the_trained_router_share_one_threshold():
    import yaml

    def threshold(path):
        return yaml.safe_load(open(path))["router"]["threshold"]

    paths = ["configs/router.yaml", "configs/router_cache.yaml", "configs/real.yaml"]
    assert len({threshold(p) for p in paths}) == 1, "copy the `make threshold` value to all three"


def test_gatewaykit_pin_matches_in_dependencies_and_uv_sources():
    import re
    import tomllib
    from pathlib import Path

    project = tomllib.loads(Path("pyproject.toml").read_text())
    [dep] = [d for d in project["project"]["dependencies"] if d.startswith("gatewaykit")]
    direct_tag = re.search(r"@(v[\d.]+)$", dep).group(1)
    assert project["tool"]["uv"]["sources"]["gatewaykit"]["tag"] == direct_tag
