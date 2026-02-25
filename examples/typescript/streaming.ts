/**
 * Streaming completions — both Ollama and vLLM endpoints.
 *
 * Run: npm run dev:stream
 *   or: npx tsx examples/typescript/streaming.ts
 */

import "dotenv/config";
import ollama from "ollama";
import OpenAI from "openai";

const OLLAMA_HOST  = process.env.OLLAMA_HOST       ?? "http://localhost:11434";
const OLLAMA_MODEL = process.env.OLLAMA_CHAT_MODEL ?? "qwen2.5:7b";
const VLLM_URL     = process.env.VLLM_BASE_URL     ?? "http://localhost:8000/v1";
const VLLM_KEY     = process.env.VLLM_API_KEY      ?? "none";
const VLLM_MODEL   = process.env.VLLM_CHAT_MODEL   ?? "meta-llama/Llama-3.2-3B-Instruct";

const PROMPT = "Write a short poem about running AI models on AMD GPUs.";

// ---------------------------------------------------------------------------
// Ollama streaming
// ---------------------------------------------------------------------------
async function streamOllama(): Promise<void> {
  console.log(`\n── Ollama streaming (${OLLAMA_MODEL}) ──────────────────────`);
  const client = new ollama.Ollama({ host: OLLAMA_HOST });

  const stream = await client.chat({
    model: OLLAMA_MODEL,
    messages: [{ role: "user", content: PROMPT }],
    stream: true,
  });

  process.stdout.write("Assistant: ");
  for await (const chunk of stream) {
    process.stdout.write(chunk.message.content);
  }
  console.log("\n");
}

// ---------------------------------------------------------------------------
// vLLM / OpenAI-compat streaming
// ---------------------------------------------------------------------------
async function streamVllm(): Promise<void> {
  console.log(`── vLLM streaming (${VLLM_MODEL}) ──────────────────────────`);
  const client = new OpenAI({ baseURL: VLLM_URL, apiKey: VLLM_KEY });

  const stream = await client.chat.completions.create({
    model: VLLM_MODEL,
    messages: [{ role: "user", content: PROMPT }],
    stream: true,
    max_tokens: 512,
  });

  process.stdout.write("Assistant: ");
  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta?.content ?? "";
    process.stdout.write(delta);
  }
  console.log("\n");
}

// ---------------------------------------------------------------------------
// Main — run whichever servers are available
// ---------------------------------------------------------------------------
async function main(): Promise<void> {
  const results = await Promise.allSettled([streamOllama(), streamVllm()]);
  for (const [i, result] of results.entries()) {
    if (result.status === "rejected") {
      const name = i === 0 ? "Ollama" : "vLLM";
      console.warn(`[${name}] Skipped — server may not be running: ${result.reason?.message}`);
    }
  }
}

main();
