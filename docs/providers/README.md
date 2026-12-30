---
layout: default
title: Providers
nav_order: 7
has_children: true
---

# Providers

OneLLM supports 25 providers, giving you access to 300+ language models through a unified interface.

## Provider List

### 🚀 Major Providers

#### OpenAI
- **Models**:
  - GPT-6 family: `gpt-6-sol`, `gpt-6-luna`
  - GPT-5 family: `gpt-5.6-sol`, `gpt-5.6-luna`, `gpt-5.5`, `gpt-5.4`, `gpt-5.4-mini`
  - Images: `gpt-image-2.6-flare`; speech: `gpt-realtime-2.1-mini`; transcription: `gpt-transcribe`
  - Embeddings: `text-embedding-3-small`, `text-embedding-3-large`
- **Features**: Function calling, JSON mode, vision, image generation, embeddings
- **Pricing**: Pay per token
- **Best for**: General purpose, production applications
- **Setup**: [OpenAI Setup Guide]({{ site.baseurl }}/setup.md#openai)

#### Anthropic
- **Models**:
  - Claude 5: `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5`
  - Claude 4: `claude-opus-4-6`, `claude-sonnet-4-6`, `claude-haiku-4-5`
- **Features**: 200K+ context, vision support
- **Pricing**: Pay per token
- **Best for**: Long context, careful reasoning
- **Setup**: [Anthropic Setup Guide]({{ site.baseurl }}/setup.md#anthropic)

#### Google AI Studio
- **Models**:
  - Gemini 3: `gemini-3.6-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`
  - Embeddings: `text-embedding-004`, `embedding-001`
- **Features**: Multimodal, 1M+ context, JSON mode
- **Pricing**: Free tier available
- **Best for**: Multimodal tasks, long context
- **Setup**: [Google Setup Guide]({{ site.baseurl }}/setup.md#google)

#### Mistral
- **Models**:
  - Latest: `mistral-large-latest`, `mistral-medium-latest`, `mistral-small-latest`
  - Specialized: `codestral` (code), `pixtral` (vision), `devstral` (development), `voxtral` (voice), `ministral` (lightweight)
- **Features**: European hosting, function calling
- **Pricing**: Pay per token
- **Best for**: EU compliance, multilingual
- **Setup**: [Mistral Setup Guide]({{ site.baseurl }}/setup.md#mistral)

### ⚡ Fast Inference Providers

#### Cerebras
- **Models**: `gpt-oss-120b`, `qwen-3.8-27b`, or your Dedicated Inference endpoint ID
- **Features**: Wafer-scale inference, streaming, JSON mode, function calling, model-dependent vision
- **Images**: Base64 data URIs only; remote image URLs are rejected
- **Best for**: Low-latency open-weight model inference
- **Setup**: [Cerebras Setup Guide](setup.md#cerebras)

#### Groq
- **Models**:
  - GPT-OSS: `openai/gpt-oss-120b`
  - Qwen (vision): `qwen/qwen3.8-27b`
- **Features**: Ultra-fast LPU inference, 10x faster
- **Pricing**: Pay per token
- **Best for**: Real-time applications, low latency
- **Setup**: [Groq Setup Guide]({{ site.baseurl }}/setup.md#groq)

#### Together AI
- **Models**:
  - DeepSeek: `deepseek-ai/DeepSeek-V4.1-Flash`
  - 50+ other open-source models
- **Features**: Open source models, custom fine-tunes
- **Pricing**: Simple per-token pricing
- **Best for**: Open source models, research
- **Setup**: [Together Setup Guide]({{ site.baseurl }}/setup.md#together)

#### Fireworks
- **Models**:
  - DeepSeek: `accounts/fireworks/models/deepseek-v4p1-flash`
- **Features**: Optimized inference, function calling
- **Pricing**: Competitive per-token
- **Best for**: Fast open model serving
- **Setup**: [Fireworks Setup Guide]({{ site.baseurl }}/setup.md#fireworks)

#### Anyscale
- **Status**: Anyscale closed its public Endpoints API in 2024. Use this provider only with your own Anyscale service, through `ONELLM_PROVIDERS__ANYSCALE__API_BASE`.

### 🌐 Specialized Providers

#### Tinker (Thinking Machines)
- **Models**: Inkling models, other Tinker base models, and saved fine-tuned checkpoints
- **Format**: `tinker/thinkingmachines/Inkling-2-Mini:peft:65536:free` or `tinker/tinker://<run-id>/sampler_weights/000080`
- **Features**: Streaming, model-dependent tool calling and vision, non-streaming reasoning output
- **Limitations**: OpenAI-compatible API is beta; JSON mode uses prompting, not server-side enforcement; no embeddings
- **Best for**: Evaluating fine-tunes and sampling from checkpoints
- **Setup**: [Tinker Setup Guide](setup.md#tinker)

#### X.AI (Grok)
- **Models**:
  - `grok-4.7`
- **Features**: 128K context window
- **Pricing**: Premium
- **Best for**: Large context, reasoning
- **Setup**: [X.AI Setup Guide]({{ site.baseurl }}/setup.md#xai)

#### Perplexity
- **Models**:
  - `sonar`, `sonar-pro`
- **Features**: Real-time web access, citations
- **Pricing**: Pay per request
- **Best for**: Current information, research
- **Setup**: [Perplexity Setup Guide]({{ site.baseurl }}/setup.md#perplexity)

#### DeepSeek
- **Models**:
  - `deepseek-flash`
- **Features**: Chinese/English bilingual
- **Pricing**: Competitive
- **Best for**: Chinese language, coding
- **Setup**: [DeepSeek Setup Guide]({{ site.baseurl }}/setup.md#deepseek)

#### Moonshot
- **Models**:
  - `kimi-k3.1-pro`, `kimi-k3`, `kimi-k3.2-flash`
- **Features**: Long-context (200K+ tokens), Chinese/English bilingual, vision support
- **Pricing**: Cost-effective (~5x cheaper than Claude/Gemini)
- **Best for**: Long-context processing, Chinese language, document analysis
- **Setup**: [Moonshot Setup Guide]({{ site.baseurl }}/setup.md#moonshot)

#### GLM (Zhipu AI)
- **Models**:
  - `glm-5.4`, `glm-5.3`, `glm-5.3-flash`
- **Features**: Chinese/English bilingual, streaming, function calling, vision
- **Pricing**: Competitive
- **Best for**: Chinese language tasks, cost-effective inference
- **Setup**: [GLM Setup Guide]({{ site.baseurl }}/setup.md#glm)

#### Cohere
- **Models**:
  - Command: `command-r-plus-08-2024`, `command-r-08-2024`
  - Embeddings: `embed-english-v3.0`, `embed-multilingual-v3.0`, `embed-english-light-v3.0`
- **Features**: RAG optimization, embeddings
- **Pricing**: Enterprise/startup plans
- **Best for**: Enterprise NLP, search
- **Setup**: [Cohere Setup Guide]({{ site.baseurl }}/setup.md#cohere)

### 🌍 Multi-Provider Gateways

#### OpenRouter
- **Models**:
  - Access 100+ models using `openrouter/{provider}/{model}` format
  - Free models: `meta-llama/llama-3.2-3b-instruct:free`, `google/gemma-2-9b-it:free`
  - Premium: `anthropic/claude-sonnet-4.6`, `openai/gpt-5.4`, `google/gemini-3.6-flash`
- **Features**: Unified billing, free models
- **Pricing**: Small markup on provider prices
- **Best for**: Model exploration, fallbacks
- **Setup**: [OpenRouter Setup Guide]({{ site.baseurl }}/setup.md#openrouter)

#### Vercel AI Gateway
- **Models**:
  - Access 100+ models using `vercel/{provider}/{model}` format
  - OpenAI: `vercel/openai/gpt-5.4-mini`, `vercel/openai/gpt-5.4`
  - Anthropic: `vercel/anthropic/claude-sonnet-4`, `vercel/anthropic/claude-opus-4`
  - Google: `vercel/google/gemini-3.6-flash`
  - Meta: `vercel/meta/llama-3.1-70b-instruct`
  - Many more providers and models
- **Features**: Unified billing, streaming, function calling, vision
- **Pricing**: Provider passthrough with optional markup
- **Best for**: Production deployments, unified billing
- **Setup**: [Vercel Setup Guide]({{ site.baseurl }}/setup.md#vercel)

### ☁️ Enterprise Cloud

#### Azure OpenAI
- **Models**:
  - The OpenAI models you deployed, under the names in your `azure.json`
- **Features**: Enterprise SLA, VNet integration
- **Pricing**: Same as OpenAI
- **Best for**: Enterprise, compliance
- **Setup**: [Azure Setup Guide]({{ site.baseurl }}/setup.md#azure)

#### AWS Bedrock
- **Models**:
  - Anthropic: `global.anthropic.claude-sonnet-4-6`, `global.anthropic.claude-haiku-4-5-20251001-v1:0`
  - Amazon: `amazon.nova-pro-v1:0`, `amazon.titan-embed-text-v2:0`
  - Any other model or inference profile ID that your account can use
- **Features**: AWS integration, multiple providers
- **Pricing**: Pay per use
- **Best for**: AWS ecosystem
- **Setup**: [Bedrock Setup Guide]({{ site.baseurl }}/setup.md#bedrock)

#### Google Vertex AI
- **Models**:
  - Gemini: `gemini-3.6-flash`, `gemini-3.5-flash` (3.6 needs the location `global`, `us` or `eu`)
- **Features**: MLOps platform, enterprise
- **Pricing**: Enterprise pricing
- **Best for**: GCP ecosystem
- **Setup**: [Vertex AI Setup Guide]({{ site.baseurl }}/setup.md#vertex)

### 💻 Local Providers

#### `local/` - In-Process Embeddings (HuggingFace)
- **Models**: Any HuggingFace embedding model by repo id
  - `local/nomic-ai/nomic-embed-text-v1.5` (Apache 2.0, Matryoshka 64/128/256/512/768)
  - `local/sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast English)
  - `local/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (50+ languages)
  - `local/BAAI/bge-small-en-v1.5`
  - Use `onellm download local/<repo-id>` to pre-download weights
- **Features**: ONNX Runtime backend (default, lean); PyTorch fallback via `onellm[local-pytorch]`; `dimensions`, `task`, `pooling`, `max_length`, and `revision` kwargs; per-repo max sequence length resolved from ONNX shape + model config + tokenizer config (no more hard-coded 512 cap); deployment ceiling via `ONELLM_LOCAL_MAX_TOKEN_LENGTH` (default 32768); git-ref pinning via `revision=<sha|tag|branch>` for reproducible deployments; class-level LRU (keyed by `(repo, revision)`) shared across `get_provider("local")` calls
- **Install**: `pip install "onellm[cache]"` (~345 MB) for CPU; `onellm[local-cuda]` for end-to-end CUDA (GPU ONNX Runtime + `faiss-gpu-cu12`); `onellm[local-pytorch]` adds the sentence-transformers fallback for repos without ONNX exports. `onellm[local-gpu]` is a deprecated alias for `onellm[local-cuda]` and will be removed in a future major release. GPU support is CUDA-only — Apple Silicon runs on the CoreML EP automatically via the plain `[cache]` wheel.
- **Pricing**: Free (self-hosted)
- **Best for**: In-process embeddings without an extra service; drop-in embedding for the semantic cache

#### Ollama
- **Models**:
  - Popular: `llama3`, `llama3.1`, `mistral`, `mixtral`, `gemma2`, `qwen2.5`
  - Code: `codellama`, `deepseek-coder-v2`, `starcoder2`
  - Vision: `llava`, `llava-phi3`, `bakllava`
  - Specialized: `dolphin-mixtral`, `wizardlm2`, `phi3`
  - Any model from [ollama.com/library](https://ollama.com/library)
- **Features**: Local hosting, model management
- **Pricing**: Free (self-hosted)
- **Best for**: Privacy, offline use
- **Setup**: [Ollama Setup Guide]({{ site.baseurl }}/setup.md#ollama)

#### llama.cpp
- **Models**:
  - Any GGUF model from HuggingFace
  - Llama: `llama-3-8b-instruct.Q4_K_M.gguf`, `llama-3.1-70b-instruct.Q4_K_M.gguf`
  - Mistral: `mistral-7b-instruct.Q4_K_M.gguf`
  - Quantization levels: Q4_K_M (recommended), Q5_K_M, Q8_0, etc.
  - Use `onellm download <model>` to fetch models
- **Features**: Direct inference, GPU support
- **Pricing**: Free (self-hosted)
- **Best for**: Maximum control, embedded
- **Setup**: [llama.cpp Setup Guide]({{ site.baseurl }}/setup.md#llama-cpp)

## Provider Comparison

### By Speed
1. **Groq** - Ultra-fast LPU (100+ tokens/sec)
2. **Fireworks** - Optimized inference
3. **Together** - Fast parallel inference
4. **OpenAI** - Reliable performance
5. **Local** - Depends on hardware

### By Context Length
1. **Google Gemini** - 1M+ tokens
2. **Moonshot Kimi** - 200K tokens
3. **Anthropic Claude** - 200K tokens
4. **X.AI Grok** - 128K tokens
5. **Perplexity** - 128K tokens

### By Price (Lowest to Highest)
1. **Local** (Ollama/llama.cpp) - Free
2. **Together/Fireworks** - Competitive
3. **OpenRouter** - Various options
4. **OpenAI/Anthropic** - Premium

### By Features
- **Function Calling**: OpenAI, Anthropic, Google, Mistral, Groq, Moonshot
- **Vision**: OpenAI, Anthropic, Google, Vertex AI, Moonshot
- **Web Search**: Perplexity
- **JSON Mode**: OpenAI, Google, Mistral, Groq, Moonshot
- **Embeddings**: OpenAI, Cohere, Google, Bedrock, HuggingFace via `local/` (ONNX-first, with PyTorch fallback)

## Model Naming Convention

Models are specified using a provider prefix to clearly identify the source:

<!-- Model naming examples -->
<table>
  <tr>
    <th>Provider</th>
    <th>Format</th>
    <th>Example</th>
  </tr>
  <tr>
    <td>OpenAI</td>
    <td><code>openai/{model}</code></td>
    <td><code>openai/gpt-5.4</code></td>
  </tr>
  <tr>
    <td>Google</td>
    <td><code>google/{model}</code></td>
    <td><code>google/gemini-3.6-flash</code></td>
  </tr>
  <tr>
    <td>Anthropic</td>
    <td><code>anthropic/{model}</code></td>
    <td><code>anthropic/claude-sonnet-4-6</code></td>
  </tr>
  <tr>
    <td>Groq</td>
    <td><code>groq/{model}</code></td>
    <td><code>groq/openai/gpt-oss-120b</code></td>
  </tr>
  <tr>
    <td>Mistral</td>
    <td><code>mistral/{model}</code></td>
    <td><code>mistral/mistral-large</code></td>
  </tr>
  <tr>
    <td>Ollama</td>
    <td><code>ollama/{model}@host:port</code></td>
    <td><code>ollama/llama3:8b@localhost:11434</code></td>
  </tr>
  <tr>
    <td>llama.cpp</td>
    <td><code>llama_cpp/{model.gguf}</code></td>
    <td><code>llama_cpp/llama-3-8b-q4_K_M.gguf</code></td>
  </tr>
  <tr>
    <td>XAI (Grok)</td>
    <td><code>xai/{model}</code></td>
    <td><code>xai/grok-4.7</code></td>
  </tr>
  <tr>
    <td>Cohere</td>
    <td><code>cohere/{model}</code></td>
    <td><code>cohere/command-r-plus-08-2024</code></td>
  </tr>
  <tr>
    <td>AWS Bedrock</td>
    <td><code>bedrock/{model}</code></td>
    <td><code>bedrock/global.anthropic.claude-sonnet-4-6</code></td>
  </tr>
  <tr>
    <td>Moonshot</td>
    <td><code>moonshot/{model}</code></td>
    <td><code>moonshot/kimi-k3</code></td>
  </tr>
</table>

### Additional Examples

```python
# Standard models
"openai/gpt-5.4-mini"
"anthropic/claude-sonnet-4-6"
"google/gemini-3.6-flash"
"groq/openai/gpt-oss-120b"
"moonshot/kimi-k3"

# Models with organization prefixes
"together/deepseek-ai/DeepSeek-V4.1-Flash"
"fireworks/accounts/fireworks/models/deepseek-v4p1-flash"
"cerebras/gpt-oss-120b"
"tinker/thinkingmachines/Inkling-2-Mini:peft:65536:free"
"tinker/tinker://<run-id>/sampler_weights/000080"

# Local models
"ollama/llama3:latest"
"llama_cpp/models/llama-3-8b-instruct.Q4_K_M.gguf"
```

## Quick Start

```python
from onellm import OpenAI

# Client works with all providers
client = OpenAI()

# Use any provider by changing model name
response = client.chat.completions.create(
    model="anthropic/claude-sonnet-4-6",  # Just change this
    messages=[{"role": "user", "content": "Hello!"}]
)
```

## Choosing a Provider

### For Production
- **OpenAI**: Most reliable, best ecosystem
- **Anthropic**: Best for complex reasoning
- **Azure OpenAI**: Enterprise requirements

### For Speed
- **Groq**: Ultra-fast responses
- **Fireworks**: Fast and affordable
- **Local**: No network latency

### For Cost
- **Local**: Free (your hardware)
- **OpenRouter**: Access to free models

### For Privacy
- **Ollama**: Fully local
- **llama.cpp**: Complete control
- **Azure/Vertex**: Enterprise privacy

## Next Steps

- [Provider Setup]({% link providers/setup.md %}) - Detailed setup instructions
- [Provider Capabilities]({% link providers/capabilities.md %}) - Feature comparison matrix