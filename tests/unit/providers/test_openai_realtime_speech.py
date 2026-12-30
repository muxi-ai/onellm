"""Tests for OpenAI speech over the Realtime API, against a local WebSocket server."""

import asyncio
import base64
import http
import io
import json
import wave

import pytest
from websockets.asyncio.server import serve

from onellm import Speech
from onellm.errors import (
    APIError,
    AuthenticationError,
    InvalidRequestError,
    RateLimitError,
    RequestTimeoutError,
    ServiceUnavailableError,
)
from onellm.providers.openai import OpenAIProvider

PCM = b"\x01\x02\x03\x04"
AUDIO = [
    {"type": "session.created"},
    {"type": "response.output_audio.delta", "delta": base64.b64encode(PCM[:2]).decode()},
    {"type": "response.output_audio.delta", "delta": base64.b64encode(PCM[2:]).decode()},
]
DONE = {"type": "response.done", "response": {"status": "completed"}}


async def run(replies, call, *, close=True, reject=None):
    """Serve ``replies`` after response.create. Return the call's result and what was sent."""
    seen = {"events": []}

    async def handler(connection):
        seen["path"] = connection.request.path
        seen["auth"] = connection.request.headers.get("Authorization")
        async for message in connection:
            event = json.loads(message)
            seen["events"].append(event)
            if event["type"] == "response.create":
                for reply in replies:
                    await connection.send(json.dumps(reply))
                if close:
                    return

    def process_request(connection, request):
        return connection.respond(reject, "nope") if reject else None

    async with serve(handler, "127.0.0.1", 0, process_request=process_request) as server:
        port = server.sockets[0].getsockname()[1]
        provider = OpenAIProvider(
            api_key="sk-test", api_base=f"http://127.0.0.1:{port}/v1", max_retries=0, timeout=1
        )
        return await call(provider), seen


@pytest.mark.asyncio
async def test_default_returns_wav():
    audio, seen = await run([*AUDIO, DONE], lambda p: p.create_speech("Hello"))

    with wave.open(io.BytesIO(audio)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 24000)
        assert f.readframes(f.getnframes()) == PCM

    assert seen["path"] == "/v1/realtime?model=gpt-realtime-2.1-mini"
    assert seen["auth"] == "Bearer sk-test"
    (event,) = seen["events"]
    response = event["response"]
    assert response["output_modalities"] == ["audio"]
    assert response["audio"]["output"]["voice"] == "alloy"
    assert response["input"][0]["content"] == [{"type": "input_text", "text": "Hello"}]


@pytest.mark.asyncio
async def test_pcm_and_speed():
    audio, seen = await run(
        [*AUDIO, DONE],
        lambda p: p.create_speech(
            "Hello", model="gpt-realtime-9", voice="marin", response_format="pcm", speed=1.2
        ),
    )

    assert audio == PCM
    assert [e["type"] for e in seen["events"]] == ["session.update", "response.create"]
    assert seen["events"][0]["session"]["audio"]["output"]["speed"] == 1.2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replies, error",
    [
        ([{"type": "error", "error": {"type": "invalid_request_error"}}], InvalidRequestError),
        ([{"type": "error", "error": {"code": "rate_limit_exceeded"}}], RateLimitError),
        (
            [*AUDIO, {"type": "response.done", "response": {"status": "incomplete"}}],
            APIError,
        ),
        ([DONE], APIError),
        (AUDIO, ServiceUnavailableError),  # closed before response.done
    ],
)
async def test_errors_never_return_partial_audio(replies, error):
    with pytest.raises(error):
        await run(replies, lambda p: p.create_speech("Hello"))


@pytest.mark.asyncio
async def test_silent_server_times_out():
    with pytest.raises(RequestTimeoutError):
        await run(AUDIO, lambda p: p.create_speech("Hello"), close=False)


@pytest.mark.asyncio
async def test_rejected_key():
    with pytest.raises(AuthenticationError):
        await run([], lambda p: p.create_speech("Hello"), reject=http.HTTPStatus.UNAUTHORIZED)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options, message",
    [
        ({"voice": "nova"}, "Voice 'nova'"),
        ({"response_format": "mp3"}, "Use 'wav' or 'pcm'"),
        ({"speed": 2.0}, "between 0.25 and 1.5"),
    ],
)
async def test_unsupported_options(options, message):
    with pytest.raises(InvalidRequestError, match=message):
        await OpenAIProvider(api_key="sk-test").create_speech("Hello", **options)


def test_sync_api_saves_file(tmp_path, monkeypatch):
    """Speech.create_sync() uses the new default model from start to finish."""
    path = tmp_path / "speech.wav"

    async def call(provider):
        monkeypatch.setattr(
            "onellm.speech.get_provider_with_fallbacks",
            lambda primary_model, **_: (provider, primary_model.split("/", 1)[1]),
        )
        return await asyncio.to_thread(Speech.create_sync, "Hello", output_file=str(path))

    audio, seen = asyncio.run(run([*AUDIO, DONE], call))

    assert seen["path"].endswith("model=gpt-realtime-2.1-mini")
    assert path.read_bytes() == audio
    assert audio[:4] == b"RIFF"
