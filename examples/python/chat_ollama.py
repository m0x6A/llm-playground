"""
Chat with a local Ollama model.
Uses both the native ollama client and the OpenAI-compatible endpoint.

Usage:
  python examples/python/chat_ollama.py
  python examples/python/chat_ollama.py --model llama3.2:3b --prompt "Hello!"
"""

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown

load_dotenv()
console = Console()

OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
CHAT_MODEL   = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b")


# ---------------------------------------------------------------------------
# Native ollama client (streaming)
# ---------------------------------------------------------------------------
def chat_native(model: str, prompt: str) -> None:
    import ollama  # type: ignore[import]

    client = ollama.Client(host=OLLAMA_HOST)

    console.rule(f"[bold green]ollama (native) — {model}")
    console.print(f"[dim]Prompt:[/] {prompt}\n")

    full_response: list[str] = []
    with console.status("Thinking…", spinner="dots"):
        stream = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
    for chunk in stream:
        token = chunk["message"]["content"]
        full_response.append(token)
        print(token, end="", flush=True)

    print()
    console.rule()
    console.print(Markdown("".join(full_response)))


# ---------------------------------------------------------------------------
# OpenAI-compatible endpoint (async streaming)
# ---------------------------------------------------------------------------
async def chat_openai_compat(model: str, prompt: str) -> None:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=f"{OLLAMA_HOST}/v1",
        api_key="ollama",  # required by the library, ignored by Ollama
    )

    console.rule(f"[bold cyan]ollama (OpenAI-compat) — {model}")
    console.print(f"[dim]Prompt:[/] {prompt}\n")

    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )

    full: list[str] = []
    async for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        full.append(delta)
        print(delta, end="", flush=True)

    print()
    console.rule()
    console.print(Markdown("".join(full)))
    await client.close()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with a local Ollama model.")
    p.add_argument("--model",  default=CHAT_MODEL, help="Ollama model tag")
    p.add_argument("--prompt", default="Explain the ROCm software stack in plain English.",
                   help="Prompt to send")
    p.add_argument("--compat", action="store_true", help="Use OpenAI-compat endpoint")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.compat:
            asyncio.run(chat_openai_compat(args.model, args.prompt))
        else:
            chat_native(args.model, args.prompt)
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as exc:
        console.print_exception()
        console.print(f"\n[red]Is Ollama running?[/] Try: ./scripts/start_ollama.sh")
        sys.exit(1)
