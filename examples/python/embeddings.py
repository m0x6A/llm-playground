"""
Text embeddings with local models.
Demonstrates three methods:
  1. Ollama embeddings endpoint  (easiest, no GPU management needed)
  2. sentence-transformers       (HuggingFace, runs via ROCm PyTorch)
  3. vLLM embeddings endpoint    (high-throughput batched embeddings)

Usage:
  python examples/python/embeddings.py
  python examples/python/embeddings.py --backend sentence-transformers
"""

import argparse
import os
import sys
import time
from typing import Literal

import numpy as np
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()

OLLAMA_HOST    = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_EMBED   = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
VLLM_BASE_URL  = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY   = os.getenv("VLLM_API_KEY", "none")

SAMPLE_DOCS = [
    "ROCm is AMD's open-source GPU compute stack.",
    "CUDA is NVIDIA's proprietary parallel computing platform.",
    "Ollama makes running large language models locally easy.",
    "vLLM provides high-throughput LLM inference.",
    "sentence-transformers produces dense vector embeddings.",
    "WSL2 brings a full Linux kernel to Windows.",
    "Python is the dominant language in AI/ML development.",
    "TypeScript adds static typing on top of JavaScript.",
]

Backend = Literal["ollama", "sentence-transformers", "vllm"]


# ---------------------------------------------------------------------------
# 1. Ollama embeddings
# ---------------------------------------------------------------------------
def embed_ollama(texts: list[str], model: str = OLLAMA_EMBED) -> np.ndarray:
    import ollama  # type: ignore[import]

    client = ollama.Client(host=OLLAMA_HOST)
    t0 = time.perf_counter()
    response = client.embed(model=model, input=texts)
    elapsed = time.perf_counter() - t0
    arr = np.array(response.embeddings, dtype=np.float32)
    console.print(f"[dim]Ollama  — {len(texts)} texts in {elapsed:.2f}s  "
                  f"| shape {arr.shape}[/]")
    return arr


# ---------------------------------------------------------------------------
# 2. sentence-transformers (local, ROCm-accelerated)
# ---------------------------------------------------------------------------
def embed_sentence_transformers(
    texts: list[str],
    model: str = "nomic-ai/nomic-embed-text-v1.5",
) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # type: ignore[import]

    t0 = time.perf_counter()
    st_model = SentenceTransformer(model, trust_remote_code=True)
    arr: np.ndarray = st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    elapsed = time.perf_counter() - t0
    console.print(f"[dim]SentTrans — {len(texts)} texts in {elapsed:.2f}s  "
                  f"| shape {arr.shape} | device {st_model.device}[/]")
    return arr  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 3. vLLM embeddings endpoint
# ---------------------------------------------------------------------------
def embed_vllm(texts: list[str], model: str = "intfloat/e5-mistral-7b-instruct") -> np.ndarray:
    from openai import OpenAI

    client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)
    t0 = time.perf_counter()
    response = client.embeddings.create(model=model, input=texts)
    arr = np.array([item.embedding for item in response.data], dtype=np.float32)
    elapsed = time.perf_counter() - t0
    console.print(f"[dim]vLLM     — {len(texts)} texts in {elapsed:.2f}s  "
                  f"| shape {arr.shape}[/]")
    return arr


# ---------------------------------------------------------------------------
# Cosine similarity & nearest-neighbour search
# ---------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarities (a: [m,d], b: [n,d]) → [m,n]."""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a_norm @ b_norm.T


def nearest_neighbours(query: str, docs: list[str], embeddings_fn, top_k: int = 3) -> None:
    console.rule(f"[bold]Query:[/] {query}")
    all_texts = [query] + docs
    vecs = embeddings_fn(all_texts)
    q_vec, doc_vecs = vecs[:1], vecs[1:]
    sims = cosine_similarity(q_vec, doc_vecs)[0]
    ranked = sorted(enumerate(docs), key=lambda x: sims[x[0]], reverse=True)

    table = Table("Rank", "Score", "Document", show_lines=True)
    for rank, (idx, doc) in enumerate(ranked[:top_k], 1):
        table.add_row(str(rank), f"{sims[idx]:.4f}", doc)
    console.print(table)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local embeddings demo.")
    p.add_argument("--backend", choices=["ollama", "sentence-transformers", "vllm"],
                   default="ollama")
    p.add_argument("--query", default="GPU compute for machine learning")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.backend == "ollama":
            fn = embed_ollama
        elif args.backend == "sentence-transformers":
            fn = embed_sentence_transformers
        else:
            fn = embed_vllm

        nearest_neighbours(args.query, SAMPLE_DOCS, fn)
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception:
        console.print_exception()
        sys.exit(1)
