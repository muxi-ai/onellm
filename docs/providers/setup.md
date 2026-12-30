---
layout: default
title: Provider Setup
parent: Providers
nav_order: 1
---

# Provider Setup Guide

Detailed setup instructions for each provider supported by OneLLM.

## Table of Contents

- [OpenAI](#openai)
- [Anthropic](#anthropic)
- [Google AI Studio](#google)
- [Mistral](#mistral)
- [Groq](#groq)
- [Cerebras](#cerebras)
- [Tinker (Thinking Machines)](#tinker)
- [Together AI](#together)
- [Fireworks](#fireworks)
- [Anyscale](#anyscale)
- [X.AI](#xai)
- [Perplexity](#perplexity)
- [DeepSeek](#deepseek)
- [Moonshot](#moonshot)
- [GLM (Zhipu AI)](#glm)
- [Cohere](#cohere)
- [OpenRouter](#openrouter)
- [Vercel AI Gateway](#vercel)
- [Azure OpenAI](#azure)
- [AWS Bedrock](#bedrock)
- [Google Vertex AI](#vertex)
- [Ollama](#ollama)
- [llama.cpp](#llama-cpp)

---

## Cerebras

### 1. Get API Key
Create an API key at [cloud.cerebras.ai](https://cloud.cerebras.ai).

### 2. Set Environment Variable
```bash
export CEREBRAS_API_KEY="your-key"
```

### 3. Test Connection
```python
from onellm import OpenAI

client = OpenAI()
response = client.chat.completions.create(
    model="cerebras/gpt-oss-120b",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=500,
    reasoning_effort="low",
)
print(response.choices[0].message["content"])
```

The default API base is `https://api.cerebras.ai/v1`. For Dedicated
Inference, use your endpoint ID after `cerebras/`. JSON mode, tool calling,
and vision depend on the model. Vision models accept base64 image data URIs,
not remote URLs. Embeddings are not supported.

See the [Cerebras API docs](https://inference-docs.cerebras.ai/resources/openai)
and [example](../../examples/providers/cerebras_example.py).

---

## Tinker

### 1. Get API Key
Create a key at [tinker.thinkingmachines.ai/keys](https://tinker.thinkingmachines.ai/keys).

### 2. Set Environment Variable
```bash
export TINKER_API_KEY="your-key"
```

### 3. Test Connection
```python
from onellm import OpenAI

client = OpenAI()
response = client.chat.completions.create(
    model="tinker/thinkingmachines/Inkling-2-Mini:peft:65536:free",
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
    max_tokens=1000,
    reasoning_effort="low",
)
message = response.choices[0].message
print(message.get("reasoning_content"))
print(message["content"])
```

### Model IDs and Endpoints
Everything after the first `tinker/` is passed through unchanged:
- Base model: `tinker/thinkingmachines/Inkling-2-Small`
- Saved checkpoint: `tinker/tinker://<run-id>/sampler_weights/000080`
- Context override: `tinker/thinkingmachines/Inkling-2-Small:peft:262144;tinker://<run-id>/sampler_weights/000080`
- Pretrained base model for `client.completions.create`: `tinker/Qwen/Qwen3.5-9B-Base`

The default base is `https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`.
Production inference requires access approval, a separate API base, and an
inference model ID ending in `:inference`:

```python
from onellm.config import update_provider_config

update_provider_config(
    "tinker", api_base="https://inference.thinkingmachines.dev/prod/oai/api/v1"
)
response = client.chat.completions.create(
    model="tinker/thinkingmachines/Inkling-2-Small:inference",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=500,
)
```

### Limitations
- The OpenAI-compatible API is beta. Model availability and access tiers may change.
- Tool calling and vision depend on the model. Inkling vision accepts base64
  image data URIs only, not remote URLs.
- The server ignores `response_format`. OneLLM falls back to a JSON system
  prompt with a warning; output is not guaranteed to be valid JSON.
- Non-streaming messages preserve `reasoning_content`. OneLLM's streaming
  delta type currently exposes answer content, not reasoning content.
- Embeddings are not supported. Pass provider-specific options such as
  `reasoning_effort` directly as keyword arguments, not inside `extra_body`.

See the [Tinker API docs](https://tinker-docs.thinkingmachines.ai/inference/openai/overview/)
and [example](../../examples/providers/tinker_example.py).

---

## OpenAI

### 1. Get API Key
1. Go to [platform.openai.com](https://platform.openai.com)
2. Sign up or log in
3. Navigate to API Keys
4. Create new secret key

### 2. Set Environment Variable
```bash
export OPENAI_API_KEY="sk-..."
```

### 3. Test Connection
```python
from onellm import OpenAI

client = OpenAI()
response = client.chat.completions.create(
    model="openai/gpt-5.4-mini",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message['content'])
```

### Available Models
- `openai/gpt-5.4` - Capable
- `openai/gpt-5.4-mini` - Faster, cheaper

---

## Anthropic

### 1. Get API Key
1. Go to [console.anthropic.com](https://console.anthropic.com)
2. Sign up for access
3. Navigate to API Keys
4. Generate key

### 2. Set Environment Variable
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="anthropic/claude-sonnet-4-6",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### Available Models
- `anthropic/claude-sonnet-4-6` - Balanced
- `anthropic/claude-haiku-4-5` - Fast, cheap

---

## Google AI Studio

### 1. Get API Key
1. Go to [makersuite.google.com](https://makersuite.google.com)
2. Sign in with Google account
3. Get API key from settings

### 2. Set Environment Variable
```bash
export GOOGLE_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="google/gemini-3.6-flash",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### Available Models
- `google/gemini-3.6-flash` - Fast, 1M context

---

## Mistral

### 1. Get API Key
1. Go to [console.mistral.ai](https://console.mistral.ai)
2. Create account
3. Navigate to API Keys
4. Create new key

### 2. Set Environment Variable
```bash
export MISTRAL_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="mistral/mistral-small-latest",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### Available Models
- `mistral/mistral-large-latest` - Most capable
- `mistral/mistral-medium-latest` - Balanced
- `mistral/mistral-small-latest` - Fast

---

## Groq

### 1. Get API Key
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up for access
3. Get API key from dashboard

### 2. Set Environment Variable
```bash
export GROQ_API_KEY="gsk_..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="groq/openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### Available Models
- `groq/openai/gpt-oss-120b` - Tools and reasoning
- `groq/qwen/qwen3.8-27b` - Vision

---

## Together AI

### 1. Get API Key
1. Go to [api.together.xyz](https://api.together.xyz)
2. Sign up
3. Get API key from account

### 2. Set Environment Variable
```bash
export TOGETHER_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="together/deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### Available Models
- See [Together's model list](https://docs.together.ai/docs/serverless-models)

---

## Fireworks

### 1. Get API Key
1. Go to [app.fireworks.ai](https://app.fireworks.ai)
2. Create account
3. Get API key

### 2. Set Environment Variable
```bash
export FIREWORKS_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="fireworks/accounts/fireworks/models/deepseek-v4p1-flash",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## Anyscale

Anyscale closed its public Endpoints API in 2024. This provider works only with your own Anyscale service:

```bash
export ANYSCALE_API_KEY="..."
export ONELLM_PROVIDERS__ANYSCALE__API_BASE="https://your-service.anyscale.com/v1"
```

---

## X.AI

### 1. Get API Key
1. Go to [x.ai](https://x.ai)
2. Request access
3. Get API key when approved

### 2. Set Environment Variable
```bash
export XAI_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="xai/grok-4.7",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## Perplexity

### 1. Get API Key
1. Go to [perplexity.ai/settings/api](https://www.perplexity.ai/settings/api)
2. Sign up
3. Generate API key

### 2. Set Environment Variable
```bash
export PERPLEXITY_API_KEY="pplx-..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="perplexity/sonar",
    messages=[{"role": "user", "content": "What's happening today?"}]
)
```

---

## DeepSeek

### 1. Get API Key
1. Go to [platform.deepseek.com](https://platform.deepseek.com)
2. Register account
3. Get API key

### 2. Set Environment Variable
```bash
export DEEPSEEK_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="deepseek/deepseek-flash",
    messages=[{"role": "user", "content": "你好!"}]
)
```

---

## Moonshot

### 1. Get API Key
1. Go to [platform.moonshot.ai](https://platform.moonshot.ai)
2. Register account  
3. Get API key from console

### 2. Set Environment Variable
```bash
export MOONSHOT_API_KEY="sk-..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="moonshot/kimi-k3",
    messages=[{"role": "user", "content": "你好!"}]
)
```

### 4. Available Models
- `kimi-k3.1-pro` - Most capable
- `kimi-k3` - Balanced
- `kimi-k3.2-flash` - Fast

### 5. Features
- **Long Context**: Up to 200K tokens
- **Multilingual**: Strong Chinese/English support
- **Vision**: Images as input
- **Cost-effective**: ~5x cheaper than Claude/Gemini

---

## GLM (Zhipu AI) {#glm}

### 1. Get API Key
1. Go to [open.bigmodel.cn](https://open.bigmodel.cn)
2. Register account
3. Navigate to API Keys section
4. Create new API key

### 2. Set Environment Variable
```bash
export GLM_API_KEY="..."
# Or alternatively:
export ZAI_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="glm/glm-5.4",
    messages=[{"role": "user", "content": "你好!"}]
)
```

### 4. Available Models
- `glm-5.4` - Most capable
- `glm-5.3` - Balanced
- `glm-5.3-flash` - Fast

### 5. Features
- **Bilingual**: Strong Chinese and English support
- **Function Calling**: Tool use capabilities
- **Streaming**: Real-time response streaming
- **Cost-effective**: Competitive pricing for Chinese market

---

## Cohere {#cohere}

### 1. Get API Key
1. Go to [dashboard.cohere.com](https://dashboard.cohere.com)
2. Sign up
3. Get API key

### 2. Set Environment Variable
```bash
export COHERE_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="cohere/command-r-plus-08-2024",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## OpenRouter

### 1. Get API Key
1. Go to [openrouter.ai](https://openrouter.ai)
2. Sign up
3. Get API key from dashboard

### 2. Set Environment Variable
```bash
export OPENROUTER_API_KEY="sk-or-..."
```

### 3. Test Connection
```python
# Access 100+ models
response = client.chat.completions.create(
    model="openrouter/meta-llama/llama-3.2-3b-instruct:free",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## Vercel AI Gateway {#vercel}

### 1. Get API Key
1. Go to [vercel.com/ai-gateway](https://vercel.com/ai-gateway)
2. Sign up or log in to Vercel
3. Navigate to AI Gateway dashboard
4. Create new API key

### 2. Set Environment Variable
```bash
export VERCEL_AI_API_KEY="..."
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="vercel/openai/gpt-5.4-mini",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### 4. Available Models
Use the format `vercel/{vendor}/{model}`:
- OpenAI: `vercel/openai/gpt-5.4-mini`, `vercel/openai/gpt-5.4`
- Anthropic: `vercel/anthropic/claude-sonnet-4`, `vercel/anthropic/claude-opus-4`
- Google: `vercel/google/gemini-3.6-flash`
- Meta: `vercel/meta/llama-3.1-70b-instruct`, `vercel/meta/llama-3.1-8b-instruct`
- xAI: `vercel/xai/grok-4.7`
- Mistral: `vercel/mistral/mistral-large-latest`
- DeepSeek: `vercel/deepseek/deepseek-flash`
- Many more providers and models

### 5. Features
- **Multi-Provider Gateway**: Access 100+ models from multiple providers
- **Unified Billing**: Single bill for all model usage
- **Streaming**: Real-time response streaming
- **Function Calling**: Tool use support for compatible models
- **Vision**: Multimodal capabilities for supported models
- **Production Ready**: Built for scale with Vercel's infrastructure

---

## Azure OpenAI {#azure}

### 1. Setup Azure Resources
1. Create Azure account
2. Create OpenAI resource
3. Deploy models
4. Get endpoint and key

### 2. Create Configuration File
Create `azure.json`:
```json
{
    "endpoint": "https://your-resource.openai.azure.com",
    "key1": "your-key",
    "deployment": {
        "gpt-5.4": {
            "endpoint": "https://your-resource.openai.azure.com",
            "deployment": "your-deployment-name",
            "subscription_key": "your-key",
            "api_version": "2024-12-01-preview"
        }
    }
}
```

Then tell OneLLM where the file is:

```bash
export AZURE_OPENAI_CONFIG_PATH="/path/to/azure.json"
```

### 3. Test Connection
```python
client = OpenAI()
response = client.chat.completions.create(
    model="azure/gpt-5.4",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## AWS Bedrock

### 1. Setup AWS
1. Create AWS account
2. Enable Bedrock models
3. Configure IAM permissions

### 2. Set the Region
OneLLM uses your normal AWS credentials (environment variables, profile or IAM role). Set the region and profile like this:

```bash
export ONELLM_PROVIDERS__BEDROCK__REGION="eu-west-1"   # default: us-east-1
export ONELLM_PROVIDERS__BEDROCK__PROFILE="my-profile"  # optional
```

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="bedrock/global.anthropic.claude-sonnet-4-6",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## Google Vertex AI

### 1. Setup GCP
1. Create GCP project
2. Enable Vertex AI API
3. Create service account
4. Download credentials JSON

### 2. Set Environment Variable
```bash
export GOOGLE_APPLICATION_CREDENTIALS="path/to/service-account.json"
export ONELLM_PROVIDERS__VERTEXAI__LOCATION="global"  # default: us-central1
```

Gemini 3.6 Flash runs only in the locations `global`, `us` and `eu`.

### 3. Test Connection
```python
response = client.chat.completions.create(
    model="vertexai/gemini-3.6-flash",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## Ollama

### 1. Install Ollama
```bash
# macOS/Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows
# Download from ollama.com
```

### 2. Pull Models
```bash
ollama pull llama3
ollama pull mistral
```

### 3. Test Connection
```python
# Default localhost
response = client.chat.completions.create(
    model="ollama/llama3",
    messages=[{"role": "user", "content": "Hello!"}]
)

# Custom endpoint
response = client.chat.completions.create(
    model="ollama/llama3@192.168.1.100:11434",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

---

## llama.cpp

### 1. Install Dependencies
```bash
pip install llama-cpp-python
```

### 2. Download Models
```bash
# Using OneLLM's utility
onellm download llama-3-8b

# Or manually download GGUF files
wget https://huggingface.co/model.gguf
```

### 3. Set Model Directory
```bash
export LLAMA_CPP_MODEL_DIR="/path/to/models"
```

### 4. Test Connection
```python
response = client.chat.completions.create(
    model="llama_cpp/llama-3-8b-instruct.gguf",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### GPU Acceleration
```python
# Configure GPU layers
client = OpenAI(
    llama_cpp_config={
        "n_gpu_layers": 35,  # Number of layers on GPU
        "n_ctx": 4096        # Context window
    }
)
```

---

## Troubleshooting

### API Key Issues
- Ensure key is set correctly
- Check for extra spaces/quotes
- Verify key hasn't expired
- Try regenerating key

### Connection Issues
- Check internet connection
- Verify firewall settings
- Try different regions (if applicable)
- Check service status pages

### Model Access
- Ensure model is available in your region
- Check if model requires special access
- Verify billing is set up
- Check quota limits

## Next Steps

- [Provider Capabilities]({% link providers/capabilities.md %}) - Compare features
- [Configuration]({% link configuration.md %}) - Advanced config
