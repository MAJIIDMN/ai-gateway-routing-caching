"""Gateway stages this project adds to gatewaykit's registries (loaded via `plugins:`)."""

from __future__ import annotations

from gatewaykit.core.registry import ROUTERS
from gatewaykit.core.schemas import ChatCompletionRequest
from pydantic import BaseModel, ConfigDict, Field


class OracleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cheap: str
    strong: str
    field: str = Field("difficulty", description="Request metadata field holding the label.")
    positive: str = Field("hard", description="Label value that goes to `strong`.")


class OracleRouter:
    """Routes on the request's own label: the upper bound a learned router is compared with."""

    def __init__(self, params: OracleParams):
        self.params = params
        self.models = {params.cheap, params.strong}

    def route(self, request: ChatCompletionRequest) -> str:
        label = (request.metadata or {}).get(self.params.field)
        return self.params.strong if str(label) == self.params.positive else self.params.cheap


@ROUTERS.register("oracle_label", OracleParams)
def oracle_label(params: OracleParams, **_) -> OracleRouter:
    """Reads a label from request metadata (offline evaluation only, never in serving)."""
    return OracleRouter(params)
