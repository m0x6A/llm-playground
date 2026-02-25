/**
 * Chat with a local Ollama model using the official ollama-js client.
 *
 * Run: npm run dev:chat
 *   or: npx tsx examples/typescript/chat_ollama.ts
 */

import "dotenv/config";
import { Ollama } from "ollama";

const OLLAMA_HOST   = process.env.OLLAMA_HOST   ?? "http://localhost:11434";
const CHAT_MODEL    = process.env.OLLAMA_CHAT_MODEL ?? "qwen2.5:7b";

const client = new Ollama({ host: OLLAMA_HOST });

// ---------------------------------------------------------------------------
// Simple single-turn chat
// ---------------------------------------------------------------------------
async function simpleChatDemo(): Promise<void> {
  console.log(`\n── Simple chat (${CHAT_MODEL}) ──────────────────────────────`);
  const response = await client.chat({
    model: CHAT_MODEL,
    messages: [{ role: "user", content: "What is ROCm and why does it matter?" }],
  });
  console.log(response.message.content);
}

// ---------------------------------------------------------------------------
// Multi-turn conversation
// ---------------------------------------------------------------------------
async function multiTurnDemo(): Promise<void> {
  console.log(`\n── Multi-turn conversation ──────────────────────────────────`);

  type Message = { role: "user" | "assistant" | "system"; content: string };
  const history: Message[] = [
    { role: "system", content: "You are a concise AI assistant. Answer in 2-3 sentences." },
  ];

  const turns = [
    "What is a vector embedding?",
    "How is it used in semantic search?",
    "Give me a one-line code example in Python.",
  ];

  for (const prompt of turns) {
    history.push({ role: "user", content: prompt });
    console.log(`\nUser: ${prompt}`);

    const response = await client.chat({ model: CHAT_MODEL, messages: history });
    const reply = response.message.content;
    history.push({ role: "assistant", content: reply });
    console.log(`Assistant: ${reply}`);
  }
}

// ---------------------------------------------------------------------------
// Check available models
// ---------------------------------------------------------------------------
async function listModels(): Promise<void> {
  console.log("\n── Locally available Ollama models ──────────────────────────");
  const { models } = await client.list();
  if (models.length === 0) {
    console.log("No models found. Pull one with: ollama pull qwen2.5:7b");
    return;
  }
  for (const m of models) {
    const sizeMB = (m.size / 1_000_000).toFixed(0);
    console.log(`  ${m.name.padEnd(40)} ${sizeMB.padStart(6)} MB`);
  }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
async function main(): Promise<void> {
  await listModels();
  await simpleChatDemo();
  await multiTurnDemo();
}

main().catch((err) => {
  console.error("Error:", err?.message ?? err);
  console.error("\nIs Ollama running? Try: ./scripts/start_ollama.sh");
  process.exit(1);
});
