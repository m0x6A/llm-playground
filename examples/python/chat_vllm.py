"""
Chat with a model served by vLLM's OpenAI-compatible endpoint.
vLLM also supports streaming, multi-turn conversations, and structured output.

Usage:
  # Start vLLM first:
  #   ./scripts/start_vllm.sh meta-llama/Llama-3.2-3B-Instruct
  python examples/python/chat_vllm.py
  python examples/python/chat_vllm.py --model "mistralai/Mistral-7B-Instruct-v0.3" --stream
"""

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from rich.console import Console
from rich.markdown import Markdown

load_dotenv()
console = Console()

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY  = os.getenv("VLLM_API_KEY", "none")
VLLM_MODEL    = os.getenv("VLLM_CHAT_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
MAX_TOKENS    = int(os.getenv("VLLM_MAX_TOKENS", "2048"))


# ---------------------------------------------------------------------------
# Sync (blocking)
# ---------------------------------------------------------------------------
def chat_sync(model: str, prompt: str, system: str | None = None) -> None:
    client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    console.rule(f"[bold green]vLLM (sync) — {model}")
    console.print(f"[dim]Prompt:[/] {prompt}\n")

    response = client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        max_tokens=MAX_TOKENS,
        temperature=0.7,
    )
    content = response.choices[0].message.content or ""
    console.print(Markdown(content))
    console.rule()
    console.print(f"[dim]Tokens used — prompt: {response.usage.prompt_tokens}, "
                  f"completion: {response.usage.completion_tokens}[/]")


# ---------------------------------------------------------------------------
# Async streaming
# ---------------------------------------------------------------------------
async def chat_stream(model: str, prompt: str, system: str | None = None) -> None:
    client = AsyncOpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    console.rule(f"[bold cyan]vLLM (streaming) — {model}")
    console.print(f"[dim]Prompt:[/] {prompt}\n")

    full: list[str] = []
    async with await client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        max_tokens=MAX_TOKENS,
        stream=True,
    ) as stream:
        async for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full.append(delta)
            print(delta, end="", flush=True)

    print("\n")
    console.rule()
    await client.close()


# ---------------------------------------------------------------------------
# Structured output (JSON mode)
# ---------------------------------------------------------------------------
def chat_json_mode(model: str, prompt: str) -> dict:
    """Ask vLLM to return a JSON object (guided decoding)."""
    client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return answers only as valid JSON objects."},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=MAX_TOKENS,
        response_format={"type": "json_object"},
    )
    import json
    content = response.choices[0].message.content or "{}"
    result = json.loads(content)
    console.print_json(data=result)
    return result


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with a local vLLM endpoint.")
    p.add_argument("--model",  default=VLLM_MODEL)
    p.add_argument("--prompt", default="What are the key differences between ROCm and CUDA?")
    p.add_argument("--system", default=None, help="Optional system prompt")
    p.add_argument("--stream", action="store_true", help="Use async streaming")
    p.add_argument("--json",   action="store_true", help="Use JSON mode")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.json:
            chat_json_mode(args.model, args.prompt)
        elif args.stream:
            asyncio.run(chat_stream(args.model, args.prompt, args.system))
        else:
            chat_sync(args.model, args.prompt, args.system)
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception:
        console.print_exception()
        console.print(f"\n[red]Is vLLM running?[/] Try: ./scripts/start_vllm.sh")
        sys.exit(1)
