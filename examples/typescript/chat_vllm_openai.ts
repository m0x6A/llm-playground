/**
 * Chat with vLLM's OpenAI-compatible endpoint using the openai SDK.
 * Works equally well against Ollama's /v1 endpoint — just change VLLM_BASE_URL.
 *
 * Run: npm run dev:vllm
 *   or: npx tsx examples/typescript/chat_vllm_openai.ts
 */

import "dotenv/config";
import OpenAI from "openai";

const BASE_URL  = process.env.VLLM_BASE_URL  ?? "http://localhost:8000/v1";
const API_KEY   = process.env.VLLM_API_KEY   ?? "none";
const MODEL     = process.env.VLLM_CHAT_MODEL ?? "meta-llama/Llama-3.2-3B-Instruct";
const MAX_TOKENS = parseInt(process.env.VLLM_MAX_TOKENS ?? "1024", 10);

const client = new OpenAI({ baseURL: BASE_URL, apiKey: API_KEY });

// ---------------------------------------------------------------------------
// Single-turn (non-streaming)
// ---------------------------------------------------------------------------
async function chatSync(prompt: string): Promise<string> {
  const response = await client.chat.completions.create({
    model: MODEL,
    messages: [{ role: "user", content: prompt }],
    max_tokens: MAX_TOKENS,
    temperature: 0.7,
  });
  return response.choices[0]?.message?.content ?? "(no response)";
}

// ---------------------------------------------------------------------------
// Structured output — JSON mode
// ---------------------------------------------------------------------------
async function chatJsonMode(prompt: string): Promise<unknown> {
  const response = await client.chat.completions.create({
    model: MODEL,
    messages: [
      {
        role: "system",
        content: "Always respond with valid JSON only. Do not include any extra text.",
      },
      { role: "user", content: prompt },
    ],
    max_tokens: MAX_TOKENS,
    response_format: { type: "json_object" },
  });
  const text = response.choices[0]?.message?.content ?? "{}";
  return JSON.parse(text);
}

// ---------------------------------------------------------------------------
// Function calling / tool use
// ---------------------------------------------------------------------------
async function chatWithTools(prompt: string): Promise<void> {
  const tools: OpenAI.Chat.Completions.ChatCompletionTool[] = [
    {
      type: "function",
      function: {
        name: "get_gpu_info",
        description: "Return information about a GPU product.",
        parameters: {
          type: "object",
          properties: {
            gpu_name: { type: "string", description: "GPU model name, e.g. RX 7900 XTX" },
          },
          required: ["gpu_name"],
        },
      },
    },
  ];

  const response = await client.chat.completions.create({
    model: MODEL,
    messages: [{ role: "user", content: prompt }],
    tools,
    tool_choice: "auto",
    max_tokens: MAX_TOKENS,
  });

  const choice = response.choices[0];
  if (choice?.finish_reason === "tool_calls" && choice.message.tool_calls) {
    for (const call of choice.message.tool_calls) {
      const args = JSON.parse(call.function.arguments);
      console.log(`  Tool call: ${call.function.name}(${JSON.stringify(args)})`);
    }
  } else {
    console.log(choice?.message?.content ?? "(no response)");
  }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
async function main(): Promise<void> {
  console.log(`\n── vLLM non-streaming  (${MODEL}) ──────────────────────────`);
  const reply = await chatSync("What is the difference between ROCm and CUDA in 3 sentences?");
  console.log(reply);

  console.log(`\n── JSON mode ───────────────────────────────────────────────`);
  const json = await chatJsonMode(
    'Return a JSON object with keys "framework" and "vendor" for ROCm.'
  );
  console.log(JSON.stringify(json, null, 2));

  console.log(`\n── Tool calling ────────────────────────────────────────────`);
  await chatWithTools("Tell me about the AMD RX 7900 XTX GPU.");
}

main().catch((err) => {
  console.error("Error:", err?.message ?? err);
  console.error("\nIs vLLM running? Try: ./scripts/start_vllm.sh");
  process.exit(1);
});
