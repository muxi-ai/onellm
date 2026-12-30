"""Tests for gpt-transcribe transcription and translation in the OpenAI provider."""

import inspect
import io
import json

import httpx
import pytest

from onellm import AudioTranscription, AudioTranslation
from onellm.errors import APIError, InvalidRequestError
from onellm.providers.openai import OpenAIProvider

TRANSCRIPT = {"text": "Hola mundo", "languages": [{"code": "es"}]}


def chat_response(content, finish_reason="stop"):
    message = {"role": "assistant", "content": content}
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish_reason}]}


@pytest.fixture
def api(monkeypatch):
    """Answer HTTP requests from a queue, and record the requests as sent on the wire."""

    class Api:
        def __init__(self):
            self.responses = []
            self.requests = []

        def handle(self, request):
            self.requests.append(request)
            body = self.responses.pop(0)
            if isinstance(body, str):
                return httpx.Response(200, text=body)
            return httpx.Response(200, json=body)

    fake = Api()

    async def get_session(_name):
        return httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)), False

    monkeypatch.setattr("onellm.providers.openai.get_session_safe", get_session)
    return fake


@pytest.fixture
def provider():
    return OpenAIProvider(api_key="sk-test-key")


def form_fields(request):
    """Return the (name, value) pairs of a multipart request, without the file."""
    boundary = request.headers["content-type"].split("boundary=")[1].encode()
    fields = []
    for part in request.content.split(b"--" + boundary)[1:-1]:
        head, value = part.strip(b"\r\n").split(b"\r\n\r\n", 1)
        if b"filename=" not in head:
            fields.append((head.split(b'name="')[1].split(b'"')[0].decode(), value.decode()))
    return fields


def test_defaults_do_not_use_whisper():
    for method in (
        AudioTranscription.create,
        AudioTranscription.create_sync,
        AudioTranslation.create,
        AudioTranslation.create_sync,
    ):
        assert inspect.signature(method).parameters["model"].default == "openai/gpt-transcribe"


@pytest.mark.asyncio
async def test_language_is_sent_as_languages(api, provider):
    api.responses = [TRANSCRIPT]
    result = await provider.create_transcription(b"audio", "gpt-transcribe", language="es")

    assert form_fields(api.requests[0]) == [("model", "gpt-transcribe"), ("languages[]", "es")]
    assert result["text"] == "Hola mundo"
    assert result["language"] == "es"
    assert result["languages"] == [{"code": "es"}]


@pytest.mark.asyncio
async def test_lists_are_sent_as_repeated_fields(api, provider):
    api.responses = [TRANSCRIPT]
    await provider.create_transcription(
        b"audio", "gpt-transcribe", languages=["en", "es"], keywords="MUXI", prompt=None
    )
    assert form_fields(api.requests[0])[1:] == [
        ("languages[]", "en"),
        ("languages[]", "es"),
        ("keywords[]", "MUXI"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "name", "expected"),
    [
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", None, b"audio.wav"),
        (b"OggS\x00\x02", "voice.oga", b"audio.ogg"),
        (b"fLaC\x00", "a.mp3", b"audio.flac"),
        (b"\x00\x00\x00\x20ftypM4A ", "", b"audio.m4a"),
        (b"\x1a\x45\xdf\xa3", "a.webm", b"audio.webm"),
        (b"ID3\x04", "a.wav", b"audio.mp3"),
        (b"\xff\xfb\x90", "a.wav", b"audio.mp3"),
        (b"\xff\xf1\x50", "a.aac", b"a.aac"),
        (b"unknown", "a.mp3", b"a.mp3"),
    ],
)
async def test_upload_is_named_after_the_real_format(api, provider, data, name, expected):
    api.responses = [TRANSCRIPT]
    file = data
    if name is not None:
        file = io.BytesIO(data)
        file.name = name
    await provider.create_transcription(file, "gpt-transcribe")
    assert b'filename="' + expected + b'"' in api.requests[0].content


@pytest.mark.asyncio
async def test_no_detected_language(api, provider):
    api.responses = [{"text": "", "languages": []}]
    result = await provider.create_transcription(b"audio", "gpt-transcribe")
    assert result["text"] == ""
    assert result["language"] is None


@pytest.mark.asyncio
async def test_text_format(api, provider):
    api.responses = ["Hola mundo"]
    result = await provider.create_transcription(b"audio", "gpt-transcribe", response_format="text")
    assert result["text"] == "Hola mundo"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["create_transcription", "create_translation"])
@pytest.mark.parametrize(
    "options",
    [
        {"response_format": "srt"},
        {"response_format": "vtt"},
        {"response_format": "verbose_json"},
        {"timestamp_granularities": ["word"]},
        {"language": "en", "languages": ["en"]},
        {"stream": True},
    ],
)
async def test_unsupported_options_fail_before_any_request(api, provider, method, options):
    with pytest.raises(InvalidRequestError):
        await getattr(provider, method)(b"audio", "gpt-transcribe", **options)
    assert api.requests == []


@pytest.mark.asyncio
async def test_whisper_still_gets_language_and_timestamps(api, provider):
    api.responses = [{"text": "Hi", "language": "english", "words": [{"word": "Hi"}]}]
    result = await provider.create_transcription(
        b"audio",
        "whisper-1",
        language="en",
        response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
    )
    assert form_fields(api.requests[0])[1:] == [
        ("language", "en"),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
    ]
    assert result["language"] == "english"
    assert result["words"] == [{"word": "Hi"}]


@pytest.mark.asyncio
async def test_translation_translates_the_transcript(api, provider):
    api.responses = [TRANSCRIPT, chat_response("Hello world")]
    result = await provider.create_translation(
        b"audio", "gpt-transcribe", response_format="text", translation_model="other-model"
    )

    paths = [request.url.path for request in api.requests]
    assert paths == ["/v1/audio/transcriptions", "/v1/chat/completions"]
    body = json.loads(api.requests[1].content)
    assert body["model"] == "other-model"
    assert body["messages"][-1] == {"role": "user", "content": "Hola mundo"}
    assert result == {"text": "Hello world", "task": "translation", "language": "en"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transcript",
    [{"text": "Hello", "languages": [{"code": "en"}]}, {"text": "", "languages": []}],
)
async def test_translation_skips_the_second_call(api, provider, transcript):
    api.responses = [transcript]
    result = await provider.create_translation(b"audio", "gpt-transcribe")
    assert result["text"] == transcript["text"]
    assert len(api.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [chat_response("Hel", "length"), chat_response(None)])
async def test_incomplete_translation_raises(api, provider, reply):
    api.responses = [TRANSCRIPT, reply]
    with pytest.raises(APIError):
        await provider.create_translation(b"audio", "gpt-transcribe")


@pytest.mark.asyncio
async def test_whisper_translation_uses_the_old_endpoint(api, provider):
    api.responses = [{"text": "Hello world"}]
    result = await provider.create_translation(b"audio", "whisper-1")
    assert [request.url.path for request in api.requests] == ["/v1/audio/translations"]
    assert result["text"] == "Hello world"
