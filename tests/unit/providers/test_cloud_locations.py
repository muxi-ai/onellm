"""Vertex AI hosts, Bedrock region and the limit name of the completions endpoint."""

import pytest

from onellm import config as config_module
from onellm.providers.bedrock import BedrockProvider
from onellm.providers.openai import OpenAIProvider
from onellm.providers.vertexai import _api_host


@pytest.mark.parametrize(
    "location, host",
    [
        ("us-central1", "us-central1-aiplatform.googleapis.com"),
        ("global", "aiplatform.googleapis.com"),
        ("us", "aiplatform.us.rep.googleapis.com"),
        ("eu", "aiplatform.eu.rep.googleapis.com"),
    ],
)
def test_vertex_host(location, host):
    assert _api_host(location) == host


@pytest.mark.parametrize("configured, expected", [("eu-west-1", "eu-west-1"), (None, "us-east-1")])
def test_bedrock_region_comes_from_the_configuration(monkeypatch, configured, expected):
    pytest.importorskip("boto3")
    monkeypatch.setattr(BedrockProvider, "_init_boto3_client", lambda self: None)
    monkeypatch.setitem(config_module.config["providers"]["bedrock"], "region", configured)
    assert BedrockProvider().region == expected
    assert BedrockProvider(region="ap-south-1").region == "ap-south-1"


@pytest.mark.asyncio
async def test_completions_send_max_tokens(monkeypatch):
    sent = {}

    async def fake_request(self, method, path, data=None, **kwargs):
        sent.update(data, path=path)
        return {"id": "1", "created": 1, "model": "m", "choices": [{"text": "hi", "index": 0}]}

    monkeypatch.setattr(OpenAIProvider, "_make_request", fake_request)
    provider = OpenAIProvider(api_key="test")
    await provider.create_completion(prompt="Say hi", model="gpt-5.4-mini", max_tokens=20)
    assert sent["path"] == "/completions"
    assert sent["max_tokens"] == 20
    assert "max_completion_tokens" not in sent
