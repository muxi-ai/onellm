#!/usr/bin/env python3
"""
Thinking Machines Tinker Provider Example

This example demonstrates how to use the Tinker provider with OneLLM.
Tinker serves Thinking Machines' Inkling models, other open-weight models,
and checkpoints you fine-tuned on Tinker through an OpenAI-compatible API.

Model IDs are passed through unchanged after the "tinker/" prefix:
- Base model:      tinker/thinkingmachines/Inkling-2-Small
- Your checkpoint: tinker/tinker://<run-id>/sampler_weights/000080
"""

import asyncio
import os

from onellm import ChatCompletion, OpenAI

# Initialize the client (it automatically detects Tinker from the model name)
# Uses TINKER_API_KEY environment variable by default
client = OpenAI()

# Free tier, handy for trying things out
MODEL = "tinker/thinkingmachines/Inkling-2-Mini:peft:65536:free"


def basic_chat_completion():
    """Chat completion. Inkling returns its reasoning separately."""
    print("=== Basic Chat Completion ===")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is 17 * 23?"}],
        max_tokens=1000,
        reasoning_effort="low",
    )

    message = response.choices[0].message
    print(f"Reasoning: {message.get('reasoning_content')}")
    print(f"Answer: {message['content']}")


def streaming_example():
    """Stream answer content; OneLLM does not expose reasoning deltas yet."""
    print("\n=== Streaming Example ===")

    asyncio.run(_stream())


async def _stream():
    # The sync client's stream=True returns an async generator, so iterate it async.
    stream = await ChatCompletion.acreate(
        model=MODEL,
        messages=[{"role": "user", "content": "Name three uses for fine-tuning."}],
        stream=True,
        max_tokens=500,
        reasoning_effort="none",
    )

    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()


def multi_turn_with_reasoning():
    """Send earlier reasoning back so the model sees how it got its answer."""
    print("\n=== Multi-turn Conversation ===")

    messages = [{"role": "user", "content": "What is 17 * 23?"}]
    reply = (
        client.chat.completions.create(model=MODEL, messages=messages, max_tokens=1000)
        .choices[0]
        .message
    )

    messages += [
        {
            "role": "assistant",
            "content": reply["content"],
            "reasoning_content": reply.get("reasoning_content"),
        },
        {"role": "user", "content": "Now add 9 to that."},
    ]
    response = client.chat.completions.create(model=MODEL, messages=messages, max_tokens=1000)
    print(f"Answer: {response.choices[0].message['content']}")


def checkpoint_example(checkpoint_path: str):
    """Sample from a checkpoint you saved during a Tinker training run."""
    print("\n=== Fine-tuned Checkpoint ===")

    response = client.chat.completions.create(
        model=f"tinker/{checkpoint_path}",
        messages=[{"role": "user", "content": "Hello!"}],
        max_tokens=500,
    )
    print(f"Response: {response.choices[0].message['content']}")


def base_model_completion():
    """Plain text continuation with a pretrained base model."""
    print("\n=== Base Model Completion ===")

    response = client.completions.create(
        model="tinker/Qwen/Qwen3.5-9B-Base",
        prompt="The three primary colors are",
        max_tokens=20,
    )
    print(f"Completion: {response.choices[0].text}")


def main():
    """Run all examples."""
    print("Thinking Machines Tinker Provider Examples\n")

    if not os.environ.get("TINKER_API_KEY"):
        print("Please set TINKER_API_KEY environment variable")
        print("Get your API key from: https://tinker.thinkingmachines.ai/keys")
        return

    try:
        basic_chat_completion()
        streaming_example()
        multi_turn_with_reasoning()
        base_model_completion()
        if os.environ.get("TINKER_CHECKPOINT"):
            checkpoint_example(os.environ["TINKER_CHECKPOINT"])
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
