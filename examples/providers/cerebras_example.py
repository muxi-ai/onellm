#!/usr/bin/env python3
"""
Cerebras Provider Example

This example demonstrates how to use the Cerebras provider with OneLLM.
Cerebras Inference runs open-weight models on wafer-scale hardware at
thousands of tokens per second through an OpenAI-compatible API.
"""

import asyncio
import base64
import os
import time

from onellm import ChatCompletion, OpenAI

# Initialize the client (it automatically detects Cerebras from the model name)
# Uses CEREBRAS_API_KEY environment variable by default
client = OpenAI()


def basic_chat_completion():
    """Basic chat completion, timed to show Cerebras throughput."""
    print("=== Basic Chat Completion ===")

    start_time = time.time()
    response = client.chat.completions.create(
        model="cerebras/gpt-oss-120b",
        messages=[{"role": "user", "content": "Explain wafer-scale chips in three sentences."}],
        max_tokens=500,
        reasoning_effort="low",
    )
    elapsed = time.time() - start_time

    print(f"Response: {response.choices[0].message['content']}")
    print(f"\nTime taken: {elapsed:.2f}s")
    print(f"Tokens/second: {response.usage['completion_tokens'] / elapsed:.0f}")


def streaming_example():
    """Streaming response."""
    print("\n=== Streaming Example ===")

    asyncio.run(_stream())


async def _stream():
    # The sync client's stream=True returns an async generator, so iterate it async.
    stream = await ChatCompletion.acreate(
        model="cerebras/gpt-oss-120b",
        messages=[{"role": "user", "content": "Write a haiku about speed."}],
        stream=True,
        max_tokens=500,
        reasoning_effort="low",
    )

    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()


def json_mode_example():
    """JSON mode for structured output."""
    print("\n=== JSON Mode Example ===")

    response = client.chat.completions.create(
        model="cerebras/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": "Return a JSON object listing three planets and their moons count.",
            }
        ],
        response_format={"type": "json_object"},
        max_tokens=500,
    )

    print(f"JSON Response: {response.choices[0].message['content']}")


def tool_use_example():
    """Function calling."""
    print("\n=== Tool Use Example ===")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    response = client.chat.completions.create(
        model="cerebras/gpt-oss-120b",
        messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
        tools=tools,
        max_tokens=500,
    )

    message = response.choices[0].message
    if message.get("tool_calls"):
        call = message["tool_calls"][0]["function"]
        print(f"Function to call: {call['name']}({call['arguments']})")
    else:
        print(f"Response: {message['content']}")


def vision_example(image_path: str):
    """Image input. Cerebras accepts images as base64 data URIs only."""
    print("\n=== Vision Example ===")

    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    response = client.chat.completions.create(
        model="cerebras/qwen-3.8-27b",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in one sentence."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                ],
            }
        ],
        max_tokens=500,
        reasoning_effort="none",
    )

    print(f"Response: {response.choices[0].message['content']}")


def main():
    """Run all examples."""
    print("Cerebras Provider Examples\n")

    if not os.environ.get("CEREBRAS_API_KEY"):
        print("Please set CEREBRAS_API_KEY environment variable")
        print("Get your API key from: https://cloud.cerebras.ai")
        return

    try:
        basic_chat_completion()
        streaming_example()
        json_mode_example()
        tool_use_example()
        if os.environ.get("CEREBRAS_EXAMPLE_IMAGE"):
            vision_example(os.environ["CEREBRAS_EXAMPLE_IMAGE"])
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
