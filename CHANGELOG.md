# CHANGELOG

## 0.20261230.0 - Current models for every provider; Realtime speech; gpt-transcribe

**Status**: Development Status :: 5 - Production/Stable

This release replaces the OpenAI models that shut down between January 6 and February 26, 2027. Defaults and some outputs change, so read the "Changed" and "Different" notes below before you update.

### Fixed: tools with GPT-5.6, GPT-6 and newer models

OpenAI's newer models reject function tools on `/v1/chat/completions`, either always or unless reasoning is off. OneLLM now sends these requests to `/v1/responses` and turns the answer back into the usual format, streaming included. Nothing changes in your code.

- This applies to GPT-5.6 and later, and only when you pass `tools`. Other requests, and all other providers, still use Chat Completions.
- OneLLM sends `store=False`, because the Responses API keeps requests by default. Pass `store=True` to change that.
- The Responses API needs a limit of at least 16 output tokens, so a lower `max_tokens` is raised to 16. `n` above 1 raises an error.

### Fixed: temperature and similar options with OpenAI models

- `gpt-5.1`, `gpt-5.2` and `gpt-5.4` accept `temperature` while reasoning is off, which is their default. OneLLM used to drop it, and now sends it. **Answers can change** if you already set `temperature` with these models.
- `top_p`, `frequency_penalty` and `presence_penalty` are now dropped where `temperature` is, because these models reject them too.
- Gateways such as OpenRouter and Vercel lost `temperature` for every model whose name starts with `openai/`, including `openai/gpt-4o`. Only reasoning models lose it now.

### Fixed: tools with Claude, Gemini, Bedrock and Cohere

These providers have their own format for tools. OneLLM now converts tools, tool calls and tool results in both directions, streaming included, so the OpenAI format works everywhere.

- **Claude and MiniMax**: `tools`, `tool_choice` and `parallel_tool_calls` work.
- **Gemini and Vertex AI**: Gemini 3 and later need a signature on every tool call. OneLLM returns it in `tool_calls[i]["extra_content"]`. Send the tool calls back unchanged to keep it; without it OneLLM sends the placeholder that Google documents.
- **Bedrock**: tools go through the Converse API.
- **Cohere**: messages, tools and streaming now follow the v2 API.
- **Different output**: `finish_reason` now has the OpenAI values (`stop`, `length`, `tool_calls`) for these providers. Claude returned `end_turn` before, for example.

### Fixed: other problems with Claude, Gemini and Cohere

- **Claude**: `temperature` and `top_p` are dropped for Claude 4.7 and later, which reject them. Claude 4.0 to 4.6 reject the two together, so only `temperature` is sent.
- **Claude**: the default `max_tokens` is 16000, up from 1000, because thinking counts toward it on Claude 5.
- **Claude**: every system message is sent. Only the first one was before. Image URLs are sent too.
- **Gemini, Vertex AI and Cohere**: streaming returned no text, and now works.

### Fixed: images with Mistral, Groq, xAI, DeepSeek, MiniMax, Cohere, Ollama and Azure

OneLLM refused images for current models of these providers, or removed them from the message with only a warning. The images now go to the API, which decides if the model can read them.

- **Different behavior**: a model that cannot read images now returns an error from the provider, instead of an answer that ignores the image.

### Fixed: options that were lost

- **Ollama**: `temperature` and `top_p` had no effect, because they were sent in a place that Ollama does not read. **Answers can change** if you set them.
- **DeepSeek, Together, GLM and Perplexity**: `max_tokens` keeps its name, because their API reference does not list `max_completion_tokens`.
- **DeepSeek**: a request with tools fails when an earlier assistant message has no `reasoning_content`. OneLLM turns thinking off for that request, unless you set `thinking` or `reasoning_effort`. Streaming chunks now include `delta.reasoning_content`, so you can keep it.
- **Azure**: deployments that are named after their model get the same fixes as OpenAI: `max_completion_tokens`, no `temperature` where the model rejects it, and the Responses API for tools with GPT-5.6 and later.
- **MiniMax**: the key is read from `MINIMAX_API_KEY`. The old name, `MINMAX_API_KEY`, was a typo and still works.

### Fixed: OpenAI image generation

OpenAI shut down DALL-E 2 and 3 on May 12, 2026, so `Image.create()` failed with its default model, and OneLLM rejected every newer OpenAI image model.

- The default image model is now `openai/gpt-image-2.6-flare`. Any `gpt-image-*` model is accepted.
- **Different output**: GPT Image models return `b64_json`, never `url`. Code that reads `result["data"][0]["url"]` must decode `b64_json`, or pass `output_dir` to save files.
- **Different options**: `quality` takes `auto`, `low`, `medium`, `high`, `xhigh` or `max`. `quality="standard"`/`"hd"`, `style` and `response_format="url"` now raise a clear error with these models.
- `output_format` is now sent to GPT Image models, so a saved `.jpg` or `.webp` file really has that format. New pass-through options: `background`, `moderation`, `output_compression`, `complexity`, `safety_identifier`.
- GPT Image requests wait at least 180 seconds, because OpenAI says they can take up to two minutes. Pass `timeout` to change it.
- DALL-E names still work for Azure and for OpenAI-compatible servers.

OpenAI may ask you to verify your organization before you can use GPT Image models.

### Changed: OpenAI text-to-speech uses the Realtime API

OpenAI shuts down `tts-1` and `tts-1-hd` on January 6, 2027. No model replaces them on `/v1/audio/speech`; OpenAI's replacement is the Realtime API.

- The default speech model is now `openai/gpt-realtime-2.1-mini`. Any `gpt-realtime*` model is accepted.
- **Different output**: the default format is WAV, not MP3. `pcm` also works (24 kHz, 16-bit, mono). Asking for `mp3`, `opus`, `aac` or `flac` raises an error, so rename any `output_file` that ends in `.mp3`.
- **Wording can change**: a Realtime model is told to read the text exactly, but OpenAI does not guarantee it. Check the audio when exact wording matters.
- **Voices**: `fable`, `nova` and `onyx` are gone. New: `ash`, `ballad`, `cedar`, `coral`, `marin`, `sage`, `verse`.
- `speed` goes up to 1.5, not 4.0.
- If you name `openai/tts-1` yourself, switch before January 6. OneLLM does not swap the model for you. The `tts-1` names still work for Azure and for OpenAI-compatible servers.
- New dependency: `websockets>=15.0`.

### Fixed: images in chat with newer OpenAI models

OpenAI shuts down `gpt-4o` and `gpt-4o-mini` on January 14, 2027, and OneLLM refused images for every OpenAI model except `gpt-4o` and `gpt-4-turbo`.

- Only known text-only models (such as `gpt-3.5-turbo` and `gpt-4`) are refused now. All other models go to the API. This also applies to providers that share the OpenAI code, such as OpenRouter and Together.
- `temperature` is dropped for GPT-6 models, as it already was for GPT-5, because they reject it.

### Changed: OpenAI transcription and translation use gpt-transcribe

OpenAI shuts down `whisper-1`, the `gpt-4o-transcribe` models and `/v1/audio/translations` on February 26, 2027. The default model for `AudioTranscription` and `AudioTranslation` is now `openai/gpt-transcribe`.

- `language="en"` still works. New options: `languages` and `keywords`, both lists. The result has a new `languages` field.
- **No timestamps or subtitles**: `gpt-transcribe` only returns text. `srt`, `vtt`, `verbose_json` and `timestamp_granularities` now raise an error with the default model, and OpenAI has no replacement. For timestamps, use `groq/whisper-large-v3` with `response_format="verbose_json"`, or name `openai/whisper-1` until the shutdown.
- **Translation takes two model calls**: `gpt-transcribe` writes the transcript, then `gpt-6-luna` translates it to English. English recordings skip the second call. Pass `translation_model` to use another OpenAI text model.
- `gpt-transcribe` rejects a file whose extension does not match its content, which Whisper accepted. OneLLM now names the upload after the real format, so raw bytes and `.oga` or `.opus` voice notes work.
- **Wording can differ**: for example, `gpt-transcribe` may write numbers as words where Whisper wrote digits.
- If you name `openai/whisper-1` yourself, switch before February 26. OneLLM does not swap the model for you. Azure is unchanged.

### Fixed: lists in audio requests

Lists such as `timestamp_granularities=["word"]` were sent in a form that OpenAI ignored, so word timestamps never came back.

### Fixed: Vertex AI and Bedrock locations, and text completions

- **Vertex AI**: the locations `global`, `us` and `eu` work. Gemini 3.6 Flash runs only there. Set one with `ONELLM_PROVIDERS__VERTEXAI__LOCATION`.
- **Bedrock**: `ONELLM_PROVIDERS__BEDROCK__REGION` and `ONELLM_PROVIDERS__BEDROCK__PROFILE` were ignored, and now work. `bedrock.json` still wins over them.
- **OpenAI**: `Completion.create` with `max_tokens` always failed, because OneLLM renamed the option. It works again, for example with `gpt-5.4-mini`.

### Documentation

- The README, docs and examples use models that still exist. Most of the old ones have been shut down by their providers.
- The setup pages for Azure, Bedrock and Vertex AI now match what the code reads.

## 0.20261227.0 - Cerebras and Tinker providers; security floors

**Status**: Development Status :: 5 - Production/Stable

### New providers

- **Cerebras** (`cerebras/<model>`, `CEREBRAS_API_KEY`): Shared Inference models and Dedicated endpoints, with JSON mode and tool calling. Vision accepts base64 data URIs only.
- **Tinker** by Thinking Machines (`tinker/<id>`, `TINKER_API_KEY`): base models and `tinker://` checkpoints. The server ignores `response_format`, so JSON output is requested through the system prompt and is not guaranteed.

### Dependency floors

- `filelock>=4.3.0` (was `>=4.2.1`), for the lock-hijack and file-overwrite advisories fixed in 4.3.0.
- Lockfile: `transformers` 5.27.1, which fixes GHSA-p9cj-vqc4-6qf6 in `transformers serve` (OneLLM does not use that command), `huggingface-hub` 2.8.0 and `filelock` 4.7.0.

## 0.20261203.0 - CI and release tooling refresh

**Status**: Development Status :: 5 - Production/Stable

No library changes. `pip install onellm` resolves to the same dependencies as 0.20261110.0; this release only refreshes CI, release tooling, and build pins.

### CI and tooling updates

- CI: `github/codeql-action` (init, analyze, upload-sarif) 4.39.3, bumped together so CodeQL stays on one version. Dependabot now groups `github/codeql-action*` updates into a single PR, so future bumps can't split the steps across versions.
- CI: `actions/setup-python` 7.1.0, `pypa/gh-action-pypi-publish` 1.14.3, `softprops/action-gh-release` 3.0.4.
- Build: `packaging` 26.4 in `requirements/build.txt`.

### Known issue: diskcache advisory (PYSEC-2026-2447)

`diskcache`, pulled in transitively by `llama-cpp-python` (`[llama]` and `[all]` extras), has an unfixed pickle-deserialization advisory ([PYSEC-2026-2447](https://osv.dev/vulnerability/PYSEC-2026-2447) / CVE-2025-69872). No patched release exists yet. OneLLM does not use `diskcache` or enable llama.cpp's disk cache, and exploitation requires local write access to the cache directory. We'll bump once upstream ships a fix.
## 0.20261110.0 - Python 3.11+ required; filelock and setuptools security floors

**Status**: Development Status :: 5 - Production/Stable

### Breaking: Python 3.10 is no longer supported

`requires-python` is now `>=3.11`. `filelock` 4.1.1 and later require Python 3.11, so raising the `filelock` floor to a patched release meant dropping 3.10. Users on Python 3.10 should pin `onellm<0.20261110.0`; pip on 3.10 will keep resolving to 0.20260922.0 automatically.

CI, RC, and release workflows now test on 3.11 only, and ruff/black target `py311`. The ruff upgrade rules replaced `asyncio.TimeoutError` with the builtin `TimeoutError` (the same class on 3.11+), so timeout handling in streaming and Bedrock is unchanged.

### Dependency floors

- `filelock>=4.2.1` (was `>=3.20.3`), in the transitive security pins.
- `setuptools>=84.1.0` added to the transitive security pins. `torch` (pulled by `[local-pytorch]`, `[local-cuda]`, and `[all]`) depends on it at runtime.
- Build backend: `build-system.requires` raised to `setuptools>=84.1.0` (was `>=83.0.0`).

### Locked and tooling updates

These refresh `uv.lock`, dev tooling, and CI; they don't change what `pip install onellm` requires.

- Locked: `urllib3` 2.8.0, `certifi` 2026.10.18, `pyasn1` 0.6.5, `fsspec` 2026.6.0, `sentence-transformers` 5.6.0, `tomli` 2.5.0, `black` 26.10.1, `pip` 26.3.
- CI: `github/codeql-action` (init, analyze, upload-sarif) 4.38.3, bumped together so CodeQL stays on one version; `ossf/scorecard-action` 2.5.0; `actions/upload-artifact` 7.0.2.
## 0.20260817.0 - Auto routing: model="auto" picks the right model per request

**Status**: Development Status :: 5 - Production/Stable

### New: auto routing via a local embedding classifier

Register a developer-authored routing map once at startup, then call any completion API with `model="auto"` (or `model="auto/<label>"` to pin a subtree). A local embedding classifier - the same multilingual model and ONNX stack the semantic cache uses, shared through `LocalProvider`'s class-level LRU - reads a deterministic slice of the conversation, scores it against each label's example phrases, and resolves to a concrete `provider/model` plus fallback chain. No API calls, no conversation data leaves the process.

```python
onellm.init_routing({
    "default": "openai/gpt-5-mini",
    "code": {
        "examples": ["fix this function", "why does this test fail?"],
        "models": ["anthropic/claude-sonnet-4-5", "openai/gpt-5"],
    },
})
response = ChatCompletion.create(model="auto", messages=[...])
response.routing  # {"resolved_path": "code", "model": "...", "scores": {...}, ...}
```

Design guarantees:

- **Strictly additive.** Nothing changes unless `init_routing()` is called; `model="auto"` without it raises `InvalidConfigurationError`. Concrete `provider/model` strings behave exactly as before.
- **Never fails to route.** Every group in the map (including the root) requires a `default`; low-confidence requests fall back to it deterministically instead of erroring. Confusable sibling labels produce an advisory warning at init, never a hard error.
- **Fail-fast configuration.** `init_routing()` validates the map schema, every referenced provider, and credential presence up front, and can apply credentials itself (`api_keys={"openai": "env:OPENAI_API_KEY", ...}`) through the same paths as `set_api_key()` - there is no routing-scoped credential store.
- **Fast.** Classification costs a few ms; a memo LRU keyed on the conversation slice makes repeated calls on an unchanged conversation ~µs. `acreate()` classifies in a thread executor so the event loop never blocks on inference.
- **Observable.** Non-streaming responses carry `response.routing` (resolved path, per-label scores, margin, source, latency); `onellm.explain_route()` dry-runs a decision without a provider call; `onellm.routing_stats()` aggregates counters; `ONELLM_ROUTING_DEBUG=1` logs what the classifier saw.

Also ships: `onellm.load_routing_map("routing.yaml")` for maps kept in version control, a `pip install "onellm[routing]"` extra (aliases `[cache]` - if you already use the semantic cache, routing adds no new dependencies), and `response.routing` declared on both response models (always present, `None` unless routed).

Interactions: routing resolves before the cache, so cached entries are keyed on the resolved model; the resolved fallback chain leads any caller-supplied `fallback_models`; `"auto"` is rejected inside `fallback_models`; the OpenAI-compatible client exempts `auto` from automatic `openai/` prefixing.

See [docs/routing.md](docs/routing.md) for the full map schema and tuning options.

## 0.20260708.1 - Single-pass unicode cleaning on the streaming hot path

**Status**: Development Status :: 5 - Production/Stable

### clean_unicode_artifacts rewritten around fast paths (#80)

Profiling a mocked-network request cycle showed `clean_unicode_artifacts()` - which runs in `__post_init__` of every response object and every streaming chunk - accounted for ~70% of per-chunk streaming overhead. It rebuilt a 60-entry replacement dict on every call, applied it as 60 sequential full-string `str.replace` passes, and finished with an uncompiled `re.sub`. Two of the 60 mappings (en/em dash) were identity no-ops.

The rewrite keeps output byte-identical (verified across 253 generated cases against the old implementation - every mapped character alone/embedded/repeated, adversarial artifact mixes, CRLF variants, Japanese text):

- `text.isascii()` skips cleaning entirely; no mapped character is ASCII and most LLM output is. ~90 ns for a typical streaming delta.
- Non-ASCII text is cleaned by one compiled character-class regex with a per-match replacement callback - a C-speed scan that pays only per match. (`str.translate` was benchmarked and loses: it does a table lookup per character.)
- The trailing-whitespace regex only runs when cheap substring checks prove a match is possible.
- The identity dash mappings were dropped; the replacement table, artifact regex, and trailing-ws regex are built once at module load.

`validate_messages()` also hoists its valid-role set to a module-level frozenset (it was rebuilt per request).

### Measured impact (mocked network)

| Path | Before | After |
| ---- | ------ | ----- |
| Per streaming chunk | 6.7 µs | 1.5 µs (4.4×) |
| Non-streaming request (20 messages) | 27.8 µs | 19.2 µs (−31%) |
| 300-chunk streamed response, library CPU | ~2 ms | ~0.45 ms |

### Known issue (not addressed here)

`validate_messages()` contains an indentation bug that makes its multimodal content validation unreachable dead code. Fixing it enables validation that has never actually run and could reject currently-working multimodal requests, so it is tracked as its own change with an audit of accepted content-part types.

## 0.20260708.0 - Lazy provider loading, provider memoization, config-leak fix

**Status**: Development Status :: 5 - Production/Stable

### Provider modules load lazily on first use (#77)

`import onellm` no longer imports all 27 provider modules eagerly. Import time drops from ~190 ms to ~95-120 ms; the remaining cost is `httpx` itself. The biggest single win: `vertexai.py` no longer drags `google.auth` + `requests` + `rich` (~53 ms) into every process that never touches Vertex AI.

Two mechanisms, both transparent to callers:

- `get_provider("name")` resolves built-in providers through a lazy spec map in `providers/base.py` (`name -> "module:ClassName"`), importing the module on first request and caching the class in the registry.
- `from onellm.providers import OpenAIProvider` still works via PEP 562 module `__getattr__`, which imports the submodule on first attribute access and caches the class on the package. Class identity is preserved (`onellm.providers.OpenAIProvider is onellm.providers.openai.OpenAIProvider`).

Behavioral notes:

- `list_providers()` now always includes every built-in (sorted), including `bedrock`/`vertexai` when their optional dependencies are missing. Previously those were silently omitted.
- `get_provider()` on a provider whose optional dependency is truly missing raises `ImportError` naming the dependency, instead of `ValueError: not supported`. In practice unreachable today - both bedrock and vertexai guard their optional imports internally.
- `register_provider()` for custom providers is unchanged and takes precedence over lazy specs.

### Default provider instances are memoized (#78)

`get_provider("openai")` previously constructed a fresh provider on every call - one config read plus a new `RetryConfig` per request, multiplied for fallback chains, which instantiate one provider per model per request. No-kwargs instances are now cached (~1.7 µs -> ~0.16 µs per resolution).

Invalidation is automatic: the cache is keyed to a config version counter bumped by `set_api_key()`, `update_provider_config()`, and `_load_env_vars()`, so credential changes transparently produce a fresh instance. `register_provider()` invalidates the entry it replaces. Calls with kwargs (`get_provider("openai", api_key=...)`) bypass the cache entirely and behave exactly as before.

Escape hatch: if you mutate `onellm.config.config` directly (not a public API), call the new `onellm.providers.base.clear_provider_cache()`.

### Bug fix: per-call kwargs leaked into global config (#78)

`get_provider_config()` returned the *live* nested config dict, and every provider `__init__` calls `.update(filtered_kwargs)` on it - so passing e.g. `timeout=5` to one provider instantiation permanently changed the global configuration for all subsequent requests. It now returns a deep copy; global writes go through `set_api_key()` / `update_provider_config()` as documented. This is also what makes memoized instances safe to share. Regression tests cover both top-level and nested key isolation.

### Hot-path trims (#78)

- `ChatCompletion.create/acreate` deep-copied all messages on every request to preserve them for cache bookkeeping, even with caching disabled (the default). The copy is now skipped unless a cache is active. Honest sizing: ~0.05 ms per 30-message request - `deepcopy` returns immutable strings as-is, so the cost scales with message *count*, not payload bytes.
- The provider-name regex in `validate_model_name()` (runs once per request plus once per fallback model) is compiled once at module load.
- OpenAI streaming computed `int(time.time())` per chunk as a `.get()` default (evaluated eagerly even though `created` is always present); the fallback timestamp is now computed once per stream.

### Test-suite hardening (#77)

Fixing the lazy loader surfaced three pre-existing test bugs that masked each other; all fixed:

- `test_config.py`'s autouse reset fixture took a shallow copy of the config, so `set_api_key("test-key", ...)` mutations survived the restore and leaked a fake key into every test that ran after the module.
- `test_openai_error_handling.py` / `test_openai_streaming.py` patched `onellm.config.get_provider_config`, which has no effect on the binding already imported into the openai provider module - the mock never applied, and the tests only passed because of the leaked key above. They now patch the provider module's binding and return a complete config.
- A failed `setup_method` skipped `teardown_method`, leaving started patchers active and cascading failures into unrelated tests.

`tests/unit/providers` in isolation went from 298 passed + 9 errors to 315 passed + 0 errors. Full suite: 534 passed.

### Migration

No action required - the public API is unchanged. Client code using `ChatCompletion`, `Embedding`, `set_api_key`, provider classes, or `get_provider()` works as before. The only callers affected are those relying on write-through mutation of the dict returned by `get_provider_config()` (which was the bug) or on `list_providers()` omitting providers with missing optional dependencies.

## 0.20260502.0 - Persist CoreML compiled model across loads

**Status**: Development Status :: 5 - Production/Stable

### CoreMLExecutionProvider now caches compiled `.mlmodelc` artifacts on disk

Every `ort.InferenceSession()` constructed against an ONNX graph on Apple Silicon used to recompile that graph into a fresh Core ML `.mlmodelc` package on every load. Without `ModelCacheDirectory` set, ORT writes the compiled artifact to a per-session temp dir that disappears the moment the session is disposed. Long-running services that re-instantiated sessions per request (or test suites that constructed multiple sessions in one process) paid the full ~5-15 s compile cost every time and watched the process VSZ balloon by tens of GBs as ORT mapped per-input-shape specialization scratch.

In one downstream tracer (MUXI Runtime's macOS `6_knowledge` end-to-end suite), this manifested as:

- Peak RSS ~8.7 GB at t≈40 s
- VSZ growing continuously to ~490 GB
- macOS jetsam SIGKILLing the process at ~280 s, before any chat-side work ran

`local/` ONNX backends now route through `_build_provider_list`, which rewrites every `CoreMLExecutionProvider` entry into a `(name, options)` tuple with three knobs:

- `ModelCacheDirectory` -> `$HF_HOME/onellm-coreml/<sanitized_repo>/<revision>/` (or `~/.cache/huggingface/onellm-coreml` when `HF_HOME` is unset). First load pays the compile cost once; every subsequent load mmaps the prebuilt `.mlmodelc`.
- `MLComputeUnits=ALL` keeps the existing ANE / GPU / CPU dispatch behavior. We are not narrowing performance, only persisting the compile artifact.
- `SpecializationStrategy=FastPrediction` (ORT >= 1.20) reduces per-input-shape recompilation. Older runtimes log "unknown option" at INFO and proceed.

Non-CoreML EPs (CUDA, ROCm, OpenVINO, plain CPU) pass through untouched - the rewrite is targeted.

### Measured impact (downstream MUXI Runtime, macOS arm64, `6_knowledge` e2e)

| Metric | Before | After (cold) | After (warm) |
| ------ | ------ | ------------ | ------------ |
| Peak RSS | 8.7 GB | 3.8 GB | 4.7 GB |
| Wall time | 280 s + SIGKILL | 90 s | 72 s |
| Cache footprint | n/a | ~14 MB / 3 models | ~14 MB / 3 models |

The cache is effectively free: a few MB on disk per `(repo, revision)` pair, kept in the same parent as the HuggingFace weights cache so a single `rm -rf $HF_HOME` wipes both. VSZ stays large after the fix because the `.mlmodelc` is mmap'd into address space - that's expected and does not count against jetsam, which acts on RSS.

### Operator knobs

```bash
# Recovery path: drop CoreML EP entirely (forces CPU/CUDA/etc.)
export ONELLM_COREML_DISABLED=true

# Override the cache root if $HF_HOME is read-only or you want a custom path
export ONELLM_COREML_CACHE_DIR=/var/cache/onellm-coreml
```

The default cache path - derived from `HF_HOME` (or `~/.cache/huggingface/onellm-coreml` when unset) - co-locates compiled artifacts with the HuggingFace weights cache so a single `rm -rf $HF_HOME` wipes both. Cache sub-directories are scoped per `(sanitized_repo, revision)` so two formations pinning different revisions of the same repo never collide.

### Compatibility

The public API of `onellm` is unchanged - the rewrite happens entirely inside `_instantiate_onnx_backend`. Tests that mocked `ort.InferenceSession(onnx_path, providers=...)` keep working because `providers` is just a list with a different element type (string for non-CoreML, `(str, dict)` tuple for CoreML).

`ModelCacheDirectory` requires onnxruntime >= 1.16 (CoreML EP options support landed there). `SpecializationStrategy` requires onnxruntime >= 1.20; older runtimes log an unknown-option notice and ignore it. We intentionally don't gate on a higher floor than the rest of the codebase already requires - the options graceful-degrade.

### Tests

Four new tests in `TestCoreMLCachePlumbing` pin the contract: CoreML EP gets options injected; `ONELLM_COREML_DISABLED=true` strips it from the provider list entirely; non-CoreML EPs pass through unmodified; revision-pinned cache dirs are kept separate. 122 -> 126 passing in `tests/unit/providers/test_local.py`.


## 0.20260428.0 - HTTP/2-capable async client (httpx) replaces aiohttp

**Status**: Development Status :: 5 - Production/Stable

### Async HTTP layer migrated from `aiohttp` to `httpx[http2]`

Every provider's async HTTP path (`Provider._make_request`, the streaming layer in `Provider._stream`, the pooled client lifecycle in `onellm/http_pool.py`, and the file-upload form in `onellm.image`) now runs on `httpx.AsyncClient` instead of `aiohttp.ClientSession`. The driving reason: `httpx[http2]` negotiates HTTP/2 via TLS ALPN out of the box, which aiohttp cannot do without third-party extensions. OpenAI, Anthropic, Google, Mistral, Cohere, Azure, Vertex AI, and Ollama all serve TLS endpoints that benefit from HTTP/2 multiplexing — one TCP connection carrying many in-flight requests instead of HoL-blocking a queue. For latency-sensitive batched workloads (semantic cache lookups, embedding fan-out) this is a measurable improvement on the same wire.

```python
# Public API is unchanged - this just runs faster on HTTP/2 endpoints now
import onellm
resp = await onellm.ChatCompletion.acreate(
    model="openai/gpt-4o-mini",
    messages=[{"role": "user", "content": "hello"}],
)
```

`http2=True` is the default in the connection pool; callers do not have to opt in. If a server downgrades to HTTP/1.1 during the ALPN handshake, `httpx` transparently falls back, so this is strictly additive.

### Why this is not just `s/aiohttp/httpx/`

The two libraries' response shapes differ in ways that affected the provider error path:

- **Status code**: aiohttp `response.status` vs httpx `response.status_code`
- **Body access**: aiohttp `await response.text()` (coroutine) vs httpx `response.text` (sync property after the body is buffered)
- **Streaming drain**: aiohttp `await response.read()` vs httpx `await response.aread()`
- **Async context manager on requests**: aiohttp wraps `client.request(...)` in an async context manager; httpx returns the response directly from the awaitable
- **Connection lifecycle**: aiohttp `await session.close()` vs httpx `await client.aclose()`

`Provider._read_response_body` and `Provider._handle_response` were rewritten to consume the httpx shape (`aread` then `text`), and every provider that overrode the request path (`Anthropic`, `Mistral`, `Ollama`, `Cohere`, `Azure`, `Vertex AI`, `Google`) was updated to call `client.request(...)` directly instead of `async with session.request(...) as response`. The streaming code in `Provider._stream` now drives `client.stream(...)` and consumes `aiter_lines()` (an async iterator in httpx, where aiohttp exposed `iter_any()` over the buffered chunks).

### Connection pool: per-host `httpx.AsyncClient` cache

`onellm.http_pool` was rewritten around `httpx.AsyncClient` instances keyed by provider pool name. Each pool entry caches one client with HTTP/2 enabled, configurable connection limits, and pooled lifecycle managed by `get_session_safe(pool_key) -> (client, is_pooled)`. Providers that bypass the pool (e.g. for streaming requests that need their own client lifetime) still get a one-shot `httpx.AsyncClient(http2=True)` with `is_pooled=False` so the request path can `await client.aclose()` itself.

Compared to the previous aiohttp pool, the wins are:

- HTTP/2 multiplexing across requests sharing a host
- Smaller per-request allocation (no `aiohttp.RequestInfo` / `ClientResponse` chain)
- Cleaner shutdown semantics (one `aclose()` call vs aiohttp's `close()` + `connector.close()` dance)

### Test mocks rewritten for the httpx response shape

Provider unit tests mocked the aiohttp shape directly — `MockResponse` exposed `status`, `text` as a coroutine, and `__aenter__`/`__aexit__` so the test could substitute for the async-context-managed request. None of that survives the migration: a fresh `tests/unit/providers/_httpx_mocks.py` module now provides `MockHttpxResponse` (mirrors `httpx.Response` exactly: `status_code`, sync `text` property, `content` bytes, `aread()`/`aclose()` async no-ops, `aiter_lines()` async iterator) and `MockHttpxClient` (mirrors `AsyncClient`: `request`/`get`/`post` return responses directly, `stream` is an async context manager, `aclose()` is awaitable). A `patch_get_session_safe(provider_module, response)` helper installs a fake `(client, is_pooled=False)` pair on any provider's `get_session_safe` symbol so each test can mock its provider's HTTP layer in one line.

Per-provider test files (`test_openai_provider.py`, `test_anthropic_provider.py`, `test_minimax.py`, `test_mistral_provider.py`, `test_ollama.py`, `test_azure.py`, `test_http_pool.py`, `tests/test_utils.py`, `tests/unit/core/test_utils.py`) were updated to consume the new shape. 530 unit tests pass against the new HTTP layer.

### Dependencies

```diff
- "aiohttp>=3.13.3",
+ "httpx[http2]>=0.27.0",
```

The `[http2]` extra pulls in `h2` (HPACK + framing). No new transitive CVE pins required. Versions `0.20260422.3` and `0.20260422.4` were development checkpoints on the migration branch and are superseded by this release.

### Migration

No action required for callers — `onellm`'s public API is unchanged. Existing code that constructs providers, awaits `ChatCompletion.acreate`, streams chunks, or uploads files continues to work.

If you depend on `onellm`'s internal HTTP layer (e.g. forking the connection pool, monkey-patching `aiohttp.ClientSession`, or asserting on `response.status` in your own tests), you'll need to migrate to the httpx shape per the table above. The provider-test fixtures in `tests/unit/providers/_httpx_mocks.py` are a working reference.


## 0.20260422.2 - `[local-cuda]` extra, GPU FAISS, EP observability

**Status**: Development Status :: 5 - Production/Stable

### Renamed `[local-gpu]` -> `[local-cuda]`; back-compat alias retained

The old `[local-gpu]` name was imprecise and misleading in two ways: it implied cross-vendor GPU support (it doesn't - `onnxruntime-gpu` is CUDA-only and so is the FAISS GPU wheel), and it shipped a half-GPU install that paired `onnxruntime-gpu` with `faiss-cpu`, so pinning it got GPU embeddings feeding a CPU vector index. This release makes the CUDA-only scope explicit and fixes the composition.

```bash
# Canonical name
pip install "onellm[local-cuda]"

# Still works (transitive alias -> same wheels, including the GPU FAISS upgrade)
pip install "onellm[local-gpu]"
```

`[local-gpu]` is scheduled for removal in a future major release. CUDA is the only GPU story today; Apple Silicon gets the CoreML EP automatically via the plain `[cache]` wheel (no extra needed), and no extras currently support DirectML, ROCm, or Metal FAISS.

### End-to-end GPU stack: `faiss-cpu` -> `faiss-gpu-cu12`

`[local-cuda]` now pulls `faiss-gpu-cu12` instead of `faiss-cpu`. Installs wire GPU ONNX Runtime *and* GPU FAISS together, which is what "the GPU extra" should have done from day one. The `faiss-gpu-cu12` wheel is the community-maintained CUDA-12 build (the official FAISS project ships GPU only via conda). CUDA 11 hosts should either install FAISS from conda or stay on `[cache]`.

`[all]` continues to pull `faiss-cpu` so it remains installable on platforms without CUDA (notably macOS). Callers who want the GPU stack should depend on `[local-cuda]` explicitly.

### Active ONNX execution provider is now logged

Every `local/` backend load emits a one-shot `INFO` log line naming the ONNX execution provider the session actually picked:

```
INFO onellm.providers.local [local/nomic-ai/nomic-embed-text-v1.5] ONNX session active EP: CUDAExecutionProvider
```

When the `onnxruntime-gpu` wheel is installed but the session falls back to `CPUExecutionProvider` (the classic driver / cuDNN / `LD_LIBRARY_PATH` trap), a `WARNING` fires instead:

```
WARNING onellm.providers.local [local/...] onnxruntime-gpu is installed but the session fell back to CPUExecutionProvider. Check CUDA driver version, cuDNN install, and LD_LIBRARY_PATH.
```

Previously a misconfigured GPU host would silently serve CPU-speed embeddings from a GPU install and users had no log signal explaining why.

### Runtime integrations

For downstream projects that ship their own GPU variant (MUXI Runtime and similar), the recommended pin for a full-GPU runtime is:

```toml
yourapp[gpu] = [
    "yourapp[base]",
    "onellm[local-cuda,local-pytorch]>=0.20260422.2",
]
```

That combination delivers:

- `onnxruntime-gpu` + `faiss-gpu-cu12` — GPU embeddings feeding a GPU vector index, end-to-end
- `sentence-transformers` with CUDA `torch` auto-selected (the PyPI default `torch` wheel on Linux x86_64 is already CUDA-enabled), so the PyTorch fallback path for HF repos without ONNX exports also runs on GPU

CPU variants are unchanged:

```toml
yourapp[base] = [
    "onellm[cache,local-pytorch]>=0.20260422.2",
]
```

Bonus: on macOS the `[cache]` wheel auto-activates the CoreML EP with no extra install, so Apple Silicon users get hardware acceleration for free from the CPU variant — a separate `[mac-gpu]` extra is not needed and is not provided.

#### Platform support matrix

| Host | `yourapp[gpu]` works? | Notes |
|---|---|---|
| Linux x86_64 + NVIDIA + CUDA 12 | yes | full GPU stack |
| Windows + NVIDIA + CUDA 12 | yes | full GPU stack |
| Linux + CUDA 11 | no | `faiss-gpu-cu12` requires CUDA 12 runtime libraries; either upgrade the host CUDA or use `yourapp[base]` and install FAISS from conda |
| macOS (Intel or Apple Silicon) | no | no CUDA on Apple hardware; use `yourapp[base]` (CoreML EP activates automatically on Apple Silicon) |
| Linux + AMD/Intel GPU | no | no supported GPU FAISS wheel today; use `yourapp[base]` |

#### Operational signal for runtimes

On the first embedding call per repo, the runtime's logs will now contain one of:

```
INFO  onellm.providers.local [local/<repo>] ONNX session active EP: CUDAExecutionProvider
```

(healthy GPU install) or:

```
WARNING onellm.providers.local [local/<repo>] onnxruntime-gpu is installed but the
         session fell back to CPUExecutionProvider. Check CUDA driver version,
         cuDNN install, and LD_LIBRARY_PATH.
```

(broken GPU install — CUDA drivers missing, cuDNN version mismatch, or `LD_LIBRARY_PATH` not set inside the runtime's container). The WARNING is your smoke-test signal: if a runtime's GPU variant is deployed somewhere and the first embedding emits that line, the host has a driver issue and the runtime is silently serving CPU-speed embeddings from a GPU-sized install. Worth piping into whatever deployment alerting the runtime already has.

#### Back-compat for existing pins

If you were already depending on `onellm[local-gpu]` directly, no action is required. The name is kept as a transitive alias that resolves to `[local-cuda]`, so existing pins continue to install and now inherit the `faiss-gpu-cu12` upgrade automatically. Migrate to `[local-cuda]` at your convenience; the alias is scheduled for removal in a future major release.

### Tests

Added `TestExecutionProviderObservability` (4 tests) covering: active-EP INFO logged on every load, GPU-wheel-with-CPU-fallback fires the WARNING, healthy CUDA install does NOT fire the WARNING, and pure CPU install is quiet. 529 unit tests pass.


## 0.20260422.1 - `revision=` kwarg for reproducible `local/` embeddings

**Status**: Development Status :: 5 - Production/Stable

### Pin HuggingFace downloads to a git ref

`local/` provider calls now accept `revision=<sha|tag|branch>` on every entry point. Before this release the kwarg was silently dropped: every download resolved to `main` regardless of what the caller passed, so embedding vectors could change between deployments whenever HuggingFace accepted a new commit on a model repo. Reproducibility was impossible without manually pre-downloading via `snapshot_download(..., revision=...)` and setting `HF_HUB_OFFLINE=1`.

```python
# Pinned to a specific commit - deterministic across deployments
await onellm.Embedding.acreate(
    model="local/nomic-ai/nomic-embed-text-v1.5",
    input=["hello"],
    revision="e04b7e4c5ea3e3d7e41e13d4c02fa5e29e0e3a0a",
)

# Omitted (or None) -> resolves main, as before (back-compat)
await onellm.Embedding.acreate(
    model="local/nomic-ai/nomic-embed-text-v1.5",
    input=["hello"],
)

# Invalid revision -> RevisionNotFoundError surfaces from HuggingFace
await onellm.Embedding.acreate(
    model="local/nomic-ai/nomic-embed-text-v1.5",
    input=["hello"],
    revision="does-not-exist",
)
```

### Threaded through every HF call site

The revision forwards to:

- `huggingface_hub.hf_hub_download` (ONNX weights discovery)
- `transformers.AutoTokenizer.from_pretrained`
- `transformers.AutoConfig.from_pretrained` (the max-length probe - config shape can differ between commits, so revision matters here too)
- `sentence_transformers.SentenceTransformer` (PyTorch fallback path)

### CLI: `onellm download --revision`

```bash
# Pin a snapshot download
onellm download local/nomic-ai/nomic-embed-text-v1.5 --revision <sha>
onellm download local/sentence-transformers/all-MiniLM-L6-v2 -R main

# Pin a GGUF download
onellm download -r TheBloke/Llama-2-7B-GGUF -f llama-2-7b.Q4_K_M.gguf -R <sha>
```

Empty string is rejected up front (`parser.error`) rather than passed to HuggingFace.

### LRU cache keys on `(repo, revision)`

The class-level LRU now keys on a tuple instead of a bare repo id. Two formations pinning different revisions of the same repo get two separate cache entries instead of colliding. The `None` (= `main`) case is its own key and stays separate from any pinned revision.

### Error contract

| Failure mode | Error | Retriable? |
|---|---|---|
| `revision=""` or non-string | `InvalidRequestError` (400) | no |
| `revision="<does-not-exist>"` | `ResourceNotFoundError` (from HF `RevisionNotFoundError`) | no |

### Migration

No action required for existing callers - omitting `revision` preserves exact current behavior. MUXI runtime PR #155 (slug syntax `local/<org>/<repo>:<revision>`) depends on this release.

---

## 0.20260422.0 - Real max-sequence-length resolution

**Status**: Development Status :: 5 - Production/Stable

### `local/` provider no longer blindly caps every model at 512 tokens

Previously every local embedding model was truncated at `max_length=512` regardless of what it actually supported, silently dropping tokens past the 512th on any longer-context model. The cap now reflects reality: the ONNX backend consults three authoritative sources at load time and uses the minimum of the sane values.

Resolution priority (most authoritative first):
1. **ONNX session's `input_ids` seq-length dim** — only set when the exporter hard-coded it, but binding when present (exceeding it crashes `onnxruntime` with `InvalidArgument`).
2. **`AutoConfig.max_position_embeddings`** — the positional embedding table size the model was trained for (Nomic v1.5 = 2048, XLM-R = 514, BERT-base = 512). This is what the model's config *declares*; some models (Nomic v1.5, Jina v3) support longer contexts at inference via RoPE NTK-scaling — see the opt-in below.
3. **`tokenizer.model_max_length`** — fallback for repos without a readable model config.

Sentinel values (`model_max_length = 10**30`, etc.) are rejected via a `1_000_000` threshold so the legacy "unlimited" convention does not silently allocate enormous tokenizer buffers.

### Per-call `max_length` override + `allow_exceed_model_max_length` opt-in

`Embedding.create()` / `acreate()` now accept `max_length=<int>`. Passing a positive value ≤ the model's advertised cap truncates for that call; passing a value larger than the cap raises `InvalidRequestError` with a clear message (no silent clamping).

```python
resp = await onellm.Embedding.acreate(
    model="local/nomic-ai/nomic-embed-text-v1.5",
    input=long_docs,
    max_length=2048,  # shorter window to save memory on a big batch
)
```

Advanced users may need to exceed the config-advertised cap — notably Nomic v1.5, whose config reports `max_position_embeddings=2048` but whose RoPE NTK-scaling supports up to 8192 tokens at inference time. Opt in explicitly:

```python
resp = await onellm.Embedding.acreate(
    model="local/nomic-ai/nomic-embed-text-v1.5",
    input=very_long_doc,
    max_length=8192,
    allow_exceed_model_max_length=True,   # logs a one-shot warning
)
```

The opt-in path logs a WARNING the first time it fires. It's opt-in rather than default because the attention memory cost grows quadratically with sequence length; encoding an 8K-token doc on Nomic can exhaust RAM on modest hardware.

The PyTorch fallback (`_PyTorchBackend`, for repos without ONNX weights) mirrors both kwargs by transiently swapping `SentenceTransformer.max_seq_length` around the call.

### Deployment safety ceiling

A new env var `ONELLM_LOCAL_MAX_TOKEN_LENGTH` (default `32768`) clamps the resolved max length at backend construction. The default is high enough that every popular embedding model works out of the box; memory-constrained hosts can lower it without patching code. Non-integer or ≤0 values are ignored with a warning and the default is used.

When the env var clamps the model's advertised cap, a one-shot WARNING explains the situation and names the env var so operators can raise the ceiling deliberately.

### Error contract

| Failure mode | Error | Retriable? |
|---|---|---|
| `max_length` not a positive integer | `InvalidRequestError` (400) | no |
| `max_length` exceeds model's cap (without opt-in) | `InvalidRequestError` (400) | no |
| `max_length` exceeds cap with `allow_exceed_model_max_length=True` | one-shot WARNING, request proceeds | — |

### Migration

No action required for existing callers. Users who want longer contexts simply stop clamping themselves — the first call after upgrade picks up the model's real cap automatically. Users who want a tighter ceiling set `ONELLM_LOCAL_MAX_TOKEN_LENGTH`.

---

## 0.20260421.0 - Local Embedding Provider

**Status**: Development Status :: 5 - Production/Stable

### `local/` embedding provider

In-process embedding provider. The `local/` prefix strips to an HF repo id (no alias table) and routes through the standard `Embedding.create()` / `Embedding.acreate()` surface.

```python
resp = await onellm.Embedding.acreate(
    model="local/nomic-ai/nomic-embed-text-v1.5",
    input="search_document: hello",
    dimensions=768,          # Matryoshka truncate + L2 renormalize
    task="search_document",  # prepend "<task>: " to every input
    pooling="mean",          # "mean" | "cls" | "max" (ONNX only)
)
```

Per-repo backend selection on cache miss: ONNX Runtime if the repo ships ONNX weights, else `sentence-transformers` (if importable) with a warning, else `InvalidConfigurationError`. An LRU (default size 2, `ONELLM_LOCAL_CACHE_SIZE`) is held at class level so repeated calls reuse the loaded backend. `trust_remote_code` defaults to `True`; `ONELLM_ALLOW_TRUST_REMOTE_CODE=false` is a kill switch. HuggingFace failures normalize to the standard `onellm.errors` classes so cross-provider `fallback_models` chains work.

### Extras (HARD BREAK on `[cache]`)

| Extra | Pulls | Notes |
|---|---|---|
| `[cache]` | onnxruntime + transformers + numpy + faiss-cpu | lean default (~345 MB) |
| `[local-gpu]` | onnxruntime-gpu + transformers + numpy + faiss-cpu | CUDA EP auto-detected |
| `[local-pytorch]` | sentence-transformers | fallback for non-ONNX repos |

The old `[cache]` pulled `sentence-transformers` (transitively torch, 500 MB - 1.5 GB). PyTorch-only repos now need `pip install 'onellm[cache,local-pytorch]'`; the mismatch error message points at the fix.

### `onellm download` snapshot mode

```bash
onellm download local/nomic-ai/nomic-embed-text-v1.5
```

Passes the id straight to `huggingface_hub.snapshot_download`. Respects `HF_HOME`. GGUF mode (`--repo-id` / `--filename`) unchanged.

### Semantic cache routes through `LocalProvider`

`cache.py` constructs its embedder via `LocalProvider` so there is one code path for loading local embedding models. Public cache API unchanged.

### Bug fixes

- **Non-JSON error bodies across aiohttp providers** (OpenAI, Anthropic, Azure OpenAI, Cohere, Google, Mistral, Vertex AI): new `Provider._read_response_body()` parses bodies tolerantly, fixing `ContentTypeError` leaks on WAF pages, gateway timeouts, and bare-text 401s.
- **OpenAI audio `response_format="text"|"srt"|"vtt"`** now returns the raw text body.
- **`LocalProvider` LRU moved to class level**: warm encode drops from ~2 s to ~150 ms.
- **ONNX `token_type_ids` synthesis**: XLM-R repos (incl. the cache's default `paraphrase-multilingual-MiniLM-L12-v2`) declare `token_type_ids` but their tokenizer doesn't emit it; synthesized as zeros.

### Infrastructure

- `@overload` on `OpenAIProvider._make_request` narrows return type on `stream: Literal[True|False]` (clears 56 mypy errors).
- Registered `slow` and `integration` pytest markers.
- Renamed `CLAUDE.md` to `AGENTS.md`.


## 0.20260415.0 - Ollama Model Discovery Fixes

**Status**: Development Status :: 5 - Production/Stable

### Bug Fixes

#### Ollama model listing and availability checks

Fixed Ollama model discovery when using the default OpenAI-compatible `/v1` base URL. Chat requests should continue using `/v1`, but model discovery must query Ollama's native root endpoint under `/api/tags`.

### Changes

- Normalized Ollama discovery endpoints so `.../v1` bases query `.../api/tags` instead of `.../v1/api/tags`
- Fixed `list_models()` and `_check_model_available()` to use the Ollama root discovery endpoint
- Added regression tests covering default and custom `/v1` discovery paths

---

## 0.20251229.0 - HTTP Connection Pooling

**Status**: Development Status :: 5 - Production/Stable

### New Features

#### HTTP Connection Pooling

Added opt-in HTTP connection pooling to reduce latency for sequential LLM calls. By reusing TCP connections, you can save 100-300ms per request that would otherwise be spent on TCP/TLS handshakes.

```python
import onellm

# Enable connection pooling (off by default)
onellm.init_pooling()

# All subsequent calls reuse HTTP connections
response = ChatCompletion.create(...)  # First call: establishes connection
response = ChatCompletion.create(...)  # Subsequent calls: 100-300ms faster!

# Cleanup on shutdown
await onellm.close_pooling()
```

**Key features:**
- **Opt-in**: Disabled by default, enable with `onellm.init_pooling()`
- **Zero-risk**: Automatically falls back to per-request sessions if pooling fails
- **Per-provider isolation**: Separate connection pools for each provider (OpenAI, Anthropic, etc.)
- **Configurable**: Customize limits with `onellm.init_pooling(max_connections=100, max_per_host=20)`

**Configuration options:**
- `max_connections`: Total connection limit (default: 100)
- `max_per_host`: Per-provider limit (default: 20)
- `keepalive_timeout`: Seconds to keep idle connections (default: 30)
- `dns_cache_ttl`: DNS cache duration in seconds (default: 300)

### Changes

- Added `onellm/http_pool.py` with `HTTPConnectionPool` class and `PoolConfig`
- Added `init_pooling()` and `close_pooling()` functions to public API
- Updated OpenAI and Anthropic providers to use connection pooling when enabled
- Added `get_session_safe()` helper for graceful fallback to per-request sessions

---

## 0.20251222.0 - Semantic Cache Improvements

**Status**: Development Status :: 5 - Production/Stable

### Bug Fixes

#### Semantic Cache False Positives

Fixed critical issues with the semantic cache that caused incorrect cache matches:

1. **System Prompt Hash Matching**: The semantic cache now includes a hash of the system prompt when matching cached responses. Previously, different LLM operations with similar user messages but different system prompts could incorrectly return cached responses from unrelated operations.

2. **Short Text Exclusion**: Messages shorter than 128 characters are now excluded from semantic matching (configurable via `min_text_length`). Short questions have misleadingly high semantic similarity scores which caused false cache hits. These short messages still benefit from exact hash matching.

3. **Stricter Default Threshold**: Default similarity threshold increased from 0.95 to 0.98 for more reliable matching.

### Changes

- Added `_extract_system_hash()` method to compute SHA256 hash of system prompt content
- Modified `_semantic_search()` to require both semantic similarity AND system hash match
- Added configurable `min_text_length` parameter (default: 128 chars) before semantic cache operations
- Changed default `similarity_threshold` from 0.95 to 0.98
- Added `caching` parameter to `ChatCompletion.create/acreate` for per-call cache bypass

---

## 0.20251218.0 - Exception Naming Improvements

**Status**: Development Status :: 5 - Production/Stable

### Breaking Changes

This release contains breaking changes to exception class names. These changes improve Python compatibility and brand consistency.

#### Exception Renames (PR #9 - Python Builtin Shadowing Fix)

The following exceptions were renamed to avoid shadowing Python's built-in exception names:

| Old Name | New Name |
|----------|----------|
| `TimeoutError` | `RequestTimeoutError` |
| `PermissionError` | `PermissionDeniedError` |

**Migration:**
```python
# Before
from onellm.exceptions import TimeoutError, PermissionError

try:
    response = client.chat.completions.create(...)
except TimeoutError:
    print("Request timed out")
except PermissionError:
    print("Permission denied")

# After
from onellm.exceptions import RequestTimeoutError, PermissionDeniedError

try:
    response = client.chat.completions.create(...)
except RequestTimeoutError:
    print("Request timed out")
except PermissionDeniedError:
    print("Permission denied")
```

#### Base Exception Rename (PR #10 - Brand Consistency)

The base exception class was renamed for brand consistency:

| Old Name | New Name |
|----------|----------|
| `MuxiLLMError` | `OneLLMError` |

**Migration:**
```python
# Before
from onellm.exceptions import MuxiLLMError

try:
    response = client.chat.completions.create(...)
except MuxiLLMError as e:
    print(f"OneLLM error: {e}")

# After
from onellm.exceptions import OneLLMError

try:
    response = client.chat.completions.create(...)
except OneLLMError as e:
    print(f"OneLLM error: {e}")
```

### Improvements

- **Exception Chaining**: All exceptions now use proper exception chaining (`raise ... from e`) for better debugging and stack traces
- **Test Suite Fixes**: Fixed test suite issues including state pollution between tests and improved mocking patterns

### Technical Details

- Exceptions no longer shadow Python builtins, preventing subtle bugs when catching exceptions
- All 373 unit tests passing with improved test isolation
- Exception hierarchy remains unchanged - only class names were updated

## 0.20251121.0 - MiniMax Provider Support

**Status**: Development Status :: 5 - Production/Stable

### New Provider

- **MiniMax**: Added support for MiniMax's M2 model series through their Anthropic-compatible API
  - **Provider name**: `minimax`
  - **API endpoint**: `https://api.minimax.io/anthropic` (international) or `https://api.minimaxi.com/anthropic` (China)
  - **Environment variable**: `MINMAX_API_KEY`
  - **Supported models**: 
    - `minimax/MiniMax-M2` - Agentic capabilities with advanced reasoning
    - `minimax/MiniMax-M2-Stable` - Optimized for high concurrency and commercial use
  - **Key features**:
    - Interleaved thinking for complex reasoning tasks
    - Tool/function calling support
    - Streaming responses
    - Anthropic-compatible API format
  - **Documentation**: Added comprehensive example at `examples/providers/minimax_example.py`

### Architecture Improvements

- **Anthropic-Compatible Provider Base**: Created `AnthropicCompatibleProvider` base class
  - Enables easy integration of providers that implement Anthropic's API format
  - Similar architecture to `OpenAICompatibleProvider` for consistency
  - MiniMax is the first provider to use this new base class
  - Zero changes required to existing Anthropic provider (fully backward compatible)

### Configuration

```python
# Using MiniMax
from onellm import OpenAI

client = OpenAI()

# Basic chat completion
response = client.chat.completions.create(
    model="minimax/MiniMax-M2",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=1000
)

# With interleaved thinking for reasoning tasks
response = client.chat.completions.create(
    model="minimax/MiniMax-M2",
    messages=[{"role": "user", "content": "Solve this problem: ..."}],
    max_tokens=500,
    thinking={"enabled": True, "budget_tokens": 20000}
)
```

### Testing

- Added 15 comprehensive unit tests for MiniMax provider
- All tests passing
- Verified Anthropic provider remains unaffected (17/17 tests passing)

### Documentation Updates

- Updated `examples/providers/README.md` to include MiniMax as provider #3
- Added `examples/providers/minimax_example.py` with usage examples
- Updated main README.md with MiniMax in provider list
- Total supported providers now: **22**

## 0.20251013.0 - Semantic Caching

**Status**: Development Status :: 5 - Production/Stable

### New Features

- **Semantic Caching**: Blazing-fast in-memory cache with intelligent semantic matching
  - **42,000-143,000x faster responses**: Cache hits return in ~7µs vs 300-1000ms for API calls
  - **50-80% cost savings**: Dramatically reduces API costs through intelligent caching
  - **Zero ongoing API costs**: Uses local multilingual embedding model (`paraphrase-multilingual-MiniLM-L12-v2`)
  - **Two-tier matching**: Hash-based exact matching (~2µs) with semantic similarity fallback (~18ms)
  - **Streaming support**: Artificial streaming for cached responses preserves natural UX
  - **TTL with refresh-on-access**: Configurable time-to-live (default: 86400s / 1 day)
  - **50+ language support**: Multilingual semantic matching out of the box
  - **LRU eviction**: Memory-bounded with configurable max entries (default: 1000)

### Cache Configuration

```python
import onellm

# Initialize semantic cache
onellm.init_cache(
    max_entries=1000,           # Maximum cache entries
    p=0.95,                     # Similarity threshold (0-1)
    hash_only=False,            # Enable semantic matching
    stream_chunk_strategy="words",  # Streaming chunking: words/sentences/paragraphs/characters
    stream_chunk_length=8,      # Chunks per yield
    ttl=86400                   # Time-to-live in seconds (1 day)
)

# Use cache with any provider
response = onellm.ChatCompletion.create(
    model="openai/gpt-4",
    messages=[{"role": "user", "content": "Explain quantum computing"}]
)

# Cache management
stats = onellm.cache_stats()    # Get hit/miss/entries stats
onellm.clear_cache()            # Clear all entries
onellm.disable_cache()          # Disable caching
```

### Performance Benchmarks

- **Hash exact match**: ~2µs (2,000,000% faster than API)
- **Semantic match**: ~18ms (1,500-5,000% faster than API)
- **Typical API call**: 300-1000ms
- **Streaming simulation**: Instant cached response with natural chunked delivery
- **Model download**: One-time 118MB download (~13s on first init)

### Technical Details

- **Dependencies**: Added `sentence-transformers>=2.0.0` and `faiss-cpu>=1.7.0` to core dependencies
- **Memory-only**: In-memory cache for long-running processes (no persistence)
- **Thread-safe**: OrderedDict-based LRU with atomic operations
- **Streaming chunking**: Four strategies (words, sentences, paragraphs, characters) for natural streaming UX
- **TTL refresh**: Cache hits refresh TTL, keeping frequently-used entries alive
- **Hash key filtering**: Excludes non-semantic parameters (`stream`, `timeout`, `metadata`) from cache key

### Documentation

- **New docs**: Comprehensive `docs/caching.md` with architecture, usage, and best practices
- **Updated README**: Highlighted semantic caching in Key Features and Advanced Features
- **Updated docs**: Added caching to `docs/README.md`, `docs/advanced-features.md`, and `docs/quickstart.md`
- **Examples**: Added `examples/cache_example.py` demonstrating all cache features

### Use Cases

**Ideal for:**
- High-traffic web applications with repeated queries
- Interactive demos and chatbots
- Development and testing environments
- API cost optimization
- Latency-sensitive applications

**Limited for:**
- Stateless serverless functions (short-lived processes)
- Highly unique, non-repetitive queries
- Contexts requiring strict data freshness

## 0.20251008.0 - ScalVer Adoption

**Status**: Development Status :: 5 - Production/Stable

### Versioning Change

- **ScalVer Adoption**: OneLLM now uses [ScalVer (Scalable Calendar Versioning)](https://scalver.org) instead of Semantic Versioning
  - Version format: `MAJOR.YYYYMMDD.PATCH` (daily cadence)
  - Current version: `0.20251008.0` (October 8, 2025)
  - MAJOR = 0 indicates alpha/experimental status per ScalVer convention
  - DATE segment uses daily format (YYYYMMDD) for maximum release flexibility
  - PATCH increments for multiple releases on the same day
  - ScalVer is SemVer-compatible, so existing tooling continues to work
  - Provides clear calendar-based release tracking while maintaining compatibility guarantees

### Why ScalVer?

ScalVer offers the best of both worlds:
- **Time-based clarity**: Know exactly when a release was made from the version number
- **SemVer compatibility**: All existing package managers and tooling work unchanged
- **Flexible cadence**: Daily format allows for rapid iteration and hotfixes
- **Breaking change tracking**: MAJOR version still signals breaking changes
- **Tool support**: Every ScalVer tag is syntactically valid SemVer 2.0

For more information about ScalVer, visit [scalver.org](https://scalver.org).

### Async Reliability

- Replaced manual event loop creation with `utils.run_async`, letting synchronous APIs safely reuse running loops in notebooks and web frameworks.
- Added Jupyter-aware fallbacks (`nest_asyncio`) and clearer guidance when sync methods are invoked from async contexts.
- Published `utils.maybe_await` to normalize sync/async callables across helpers.

### Input Validation Guardrails

- Introduced `onellm.validators` to enforce safe ranges for temperature, token limits, penalties, stop sequences, and related parameters.
- Added provider-aware model validation so invalid OpenAI, Anthropic, Mistral, and other model names fail fast with actionable messages.

### Secure File Handling & Streaming

- Hardened `File.upload`/`File.aupload` by sanitizing filenames, enforcing extension and MIME allowlists, and streaming-safe size limits for files, bytes, and file-like objects.
- Propagated validated filenames through every provider while closing directory traversal, TOCTOU, and race-condition gaps surfaced in review.
- Stabilized Amazon Bedrock streaming with aligned async usage, higher timeouts, and queue handling fixes.

### Testing & Security Evidence

- Added dedicated unit and integration coverage for async helper behavior, file validation, and provider upload regressions.
- Captured proactive security scan results and remediation reports documenting the hardening work.

## 0.1.4 - Vercel AI Gateway & 2025 Model Updates

**Status**: Development Status :: 5 - Production/Stable

### New Providers

- **Vercel AI Gateway**: Added OpenAI-compatible provider for Vercel AI Gateway
  - Access 100+ models from OpenAI, Anthropic, Google, Meta, xAI, Mistral, DeepSeek, and more
  - API Base: `https://ai-gateway.vercel.sh/v1`
  - Model naming: `vercel/vendor/model` (e.g., `vercel/openai/gpt-4o-mini`, `vercel/anthropic/claude-sonnet-4`)
  - Supports streaming, JSON mode, function calling, and vision capabilities
  - Authentication via `VERCEL_AI_API_KEY` environment variable

### Model Updates (2025 Releases)

- **OpenAI**: Added GPT-5 family (gpt-5, gpt-5-pro, gpt-5-mini, gpt-5-nano)
- **Anthropic**: Added Claude 4 family (claude-sonnet-4.5, claude-opus-4.1, claude-sonnet-4, claude-opus-4)
- **Google**: Added Gemini 2.5 family (gemini-2.5-pro, gemini-2.5-flash, gemini-2.5-flash-lite, gemini-2.5-flash-image)
- **Mistral**: Added specialized models (codestral, pixtral, devstral, voxtral, ministral)

### Documentation

- Updated provider count from 20 to 21 across all documentation
- Added comprehensive provider documentation with model lists
- Added Vercel setup guide and examples

## 0.1.3 - Cache Metrics & GLM Provider

**Status**: Development Status :: 5 - Production/Stable

### Enhancements

- **Cache-Aware Usage Metrics**: Extended `UsageInfo` with `*_cached`/`*_uncached` counts while keeping totals intact for billing parity.
  - OpenAI adapter now surfaces cache hits via `prompt_tokens_details.cached_tokens`.
  - Anthropic adapter maps `cache_read_input_tokens` / `cache_creation_input_tokens` into the unified schema.
  - All consumers continue to receive `total_tokens` plus new fields defaulting to 0 when providers omit cache data.

### New Providers

- **GLM (Zhipu AI)**: Added OpenAI-compatible provider targeting `https://api.z.ai/api/paas/v4`.
  - Enables access to GLM-4 model family with streaming, JSON mode, tool calling, and vision support.
  - Reads credentials from `GLM_API_KEY` or the `ZAI_API_KEY` environment variable.

### Maintenance

- Adjusted configuration loader to accept multiple environment variable aliases per provider.
- Added focused unit tests covering cache usage normalization and GLM provider initialization.

## 0.1.2 - OpenAI Provider Compatibility Updates

**Status**: Development Status :: 5 - Production/Stable

### Bug Fixes

- **OpenAI Provider Parameter Updates**: Fixed compatibility issues with newer OpenAI models
  - Automatically converts `max_tokens` to `max_completion_tokens` for all OpenAI models
  - Removes `temperature` parameter for GPT-5 and o-series models that only support default temperature
  - Ensures compatibility with GPT-5, o1, o3, and future OpenAI model releases
  - Backward compatible - existing code using `max_tokens` continues to work without changes

### Technical Details

- Models starting with `gpt-5` or `o` now have temperature parameter automatically removed
- All OpenAI API calls now use `max_completion_tokens` instead of deprecated `max_tokens`
- Changes are transparent to users - no code modifications required

## 0.1.1 - Moonshot Provider Addition

**Status**: Development Status :: 5 - Production/Stable

### New Features

- **Moonshot Provider**: Added support for Moonshot AI's Kimi models with long-context capabilities
  - Support for `moonshot-v1-8k`, `moonshot-v1-32k`, `moonshot-v1-128k` models
  - Support for experimental `kimi-k2-0711-preview` model
  - Long-context processing up to 200,000 tokens
  - Multilingual support with strong Chinese language capabilities
  - Vision and audio input support via Kimi-VL and Kimi-Audio models
  - Streaming, function calling, and JSON mode support
  - Uses `MOONSHOT_API_KEY` environment variable for authentication

### Provider Count Update

- **19 Total Providers**: OneLLM now supports 19 providers (up from 18)
- **300+ Models**: Access to Moonshot's model family adds to the comprehensive model coverage

### Documentation Updates

- Updated README.md to include Moonshot in the supported providers list
- Added comprehensive examples in `examples/providers/moonshot_example.py`
- Full test coverage with real API integration tests

## 0.1.0 - Production Release

**Status**: Development Status :: 5 - Production/Stable

This release marks OneLLM's transition from beta to production-ready status, with a mature and stable codebase suitable for production deployments.

### Major Achievements

- **18 Implemented Providers**: Full support for OpenAI, Anthropic, Google, Azure, Bedrock, Mistral, Groq, Together, Anyscale, Fireworks, DeepSeek, Perplexity, OpenRouter, X.AI, Cohere, Vertex AI, Ollama, and llama.cpp
- **300+ Accessible Models**: Comprehensive model coverage across all major LLM families
- **Extensive Test Suite**: 400+ passing tests ensuring reliability
- **Complete Documentation**: Full Jekyll-based documentation site with guides, API reference, and examples

### New Features

- **Enhanced Fallback System**: Improved fallback mechanism with configurable retry strategies
- **Auto-Retry Support**: Automatic retries with exponential backoff for transient failures
- **JSON Mode**: Structured output support for compatible providers
- **Multi-Modal Enhancements**: Better support for vision and audio across providers
- **Advanced Configuration**: Fine-grained control over timeouts, retries, and fallback behavior
- **Local Model Support**: Seamless integration with Ollama and llama.cpp for local inference
- **CLI Model Download**: Built-in `onellm download` command to fetch GGUF models from HuggingFace

### Provider Additions

- OpenAI
- Anthropic
- Google
- Mistral
- Groq
- Together
- Fireworks
- Anyscale
- X.AI
- Perplexity
- DeepSeek
- Cohere
- OpenRouter
- Azure
- Bedrock
- Vertex AI
- Ollama
- llama.cpp

### Improvements

- **API Refinements**: Cleaner separation between `ChatCompletion`, `Completion`, and `Embedding` interfaces
- **Error Handling**: More descriptive error messages with provider-specific context
- **Performance**: Optimized provider routing and response processing
- **Type Safety**: Enhanced type hints for better IDE support
- **Documentation**: Comprehensive guides for migration, advanced features, and best practices

### Development Experience

- **Clean Test Organization**: Tests reorganized into logical unit/integration structure
- **Provider Templates**: Simplified process for adding new providers
- **CLI Tools**: Built-in model download utility for GGUF files
- **Example Library**: Extensive examples covering all major use cases

### Breaking Changes

None - This release maintains full backward compatibility with previous versions.

### Migration Notes

For users upgrading from earlier versions:
- No code changes required
- New features are opt-in through configuration
- Fallback syntax now uses `fallback_models` parameter instead of list-based model specification
- Import pattern remains the same: `from onellm import ChatCompletion`

## 0.0.7

Added an automatic unicode artifact cleaning to prevent AI detection.

- Universal Coverage: All response types (chat, streaming, completion) automatically cleaned
- Invisible Character Removal: Eliminates zero-width spaces, directional marks, and other AI-injected artifacts
- Multi-Modal Support: Handles both text and mixed-content responses
- Zero Configuration: Applied by default to all providers without code changes
- Preserves Legitimate Content: Maintains Hebrew, Arabic, Chinese, and other international text

Impact: Prevents plagiarism detectors and AI detection tools from flagging OneLLM responses based on invisible Unicode patterns commonly inserted by AI models.

## 0.0.6

- PyPi stuff

## 0.0.3

- Changed license from AGPL-3.0 to Apache-2.0 for broader adoption and easier integration
- Updated license classifiers in pyproject.toml
- Updated license badge in README.md
- Updated license section in documentation

## 0.0.2

- Initial public release
- Added support for OpenAI provider
- Implemented core API interfaces
- Added comprehensive error handling
- Added streaming support
- Added retry mechanisms
- Added model fallback chains
- Added multi-modal capabilities

## 0.0.1 (Initial Release)

The initial release of OneLLM includes a comprehensive set of features providing a complete provider-agnostic interface for large language models.

### Core Architecture

- Provider-agnostic design with consistent interface across all providers
- Consistent provider/model naming convention (`provider/model` format)
- Provider interface with factory pattern for easy extensibility
- OpenAI-compatible public API design
- Flexible configuration system supporting environment variables and runtime settings
- Full type annotation support throughout the codebase

### Error Handling

- Comprehensive error taxonomy covering all common LLM API failure modes
- Standardized error handling across all providers
- Provider-specific error mapping to unified error types
- Informative error messages with context and resolution suggestions

### API Capabilities

- Chat completions API (sync/async)
- Text completions API (sync/async)
- Embeddings API (sync/async)
- File upload/download capabilities
- Audio transcription and translation
- Text-to-speech (TTS) synthesis
- Image generation (DALL-E compatible)

### Advanced Features

- Streaming response support with token-by-token processing
- JSON mode for structured outputs
- Automatic retries with configurable backoff strategies
- Model fallback chains for enhanced reliability
- Provider capability flags for feature detection
- Multi-modal support (text, images, audio)

### OpenAI Provider

- Complete implementation of all OpenAI API endpoints
- Support for all GPT models
- DALL-E image generation
- Whisper transcription and translation
- TTS voice synthesis
- Full compatibility with OpenAI SDK patterns

### Multi-Modal Support

- Vision input for image analysis (GPT-4 Vision compatible)
- Audio transcription and translation
- Text-to-speech capabilities
- Image generation

### Quality Assurance

- Comprehensive test suite
- Unit and integration tests for all components
- Error handling and edge case testing
- Mock provider implementations for testing
- Test coverage for all API endpoints

### Documentation

- Complete API documentation via docstrings
- Annotated type definitions for all models and interfaces
- Comprehensive examples for all major features
- Detailed frontmatter in examples explaining purpose and usage
- Implementation guides for custom providers

### Developer Experience

- Drop-in replacement for OpenAI's client with minimal code changes
- Familiar API patterns for OpenAI users
- Consistent experience across providers
- Enhanced reliability through fallbacks and retries
- Simple configuration and setup
