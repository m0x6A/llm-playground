/**
 * Generate embeddings from Ollama's embedding endpoint.
 * Demonstrates cosine similarity and nearest-neighbour search in TypeScript.
 *
 * Run: npm run dev:embed
 *   or: npx tsx examples/typescript/embeddings.ts
 */

import "dotenv/config";
import ollama from "ollama";

const OLLAMA_HOST  = process.env.OLLAMA_HOST       ?? "http://localhost:11434";
const EMBED_MODEL  = process.env.OLLAMA_EMBED_MODEL ?? "nomic-embed-text";

const client = new ollama.Ollama({ host: OLLAMA_HOST });

const DOCS = [
  "ROCm is AMD's open-source GPU compute stack.",
  "CUDA is NVIDIA's proprietary parallel computing platform.",
  "Ollama makes running large language models locally easy.",
  "vLLM provides high-throughput LLM inference.",
  "sentence-transformers produces dense vector embeddings.",
  "WSL2 brings a full Linux kernel to Windows.",
  "TypeScript adds static typing on top of JavaScript.",
];

// ---------------------------------------------------------------------------
// Math helpers (no external dependencies)
// ---------------------------------------------------------------------------
function dot(a: number[], b: number[]): number {
  return a.reduce((acc, v, i) => acc + v * (b[i] ?? 0), 0);
}

function norm(a: number[]): number {
  return Math.sqrt(dot(a, a));
}

function cosineSimilarity(a: number[], b: number[]): number {
  const denom = norm(a) * norm(b);
  return denom === 0 ? 0 : dot(a, b) / denom;
}

// ---------------------------------------------------------------------------
// Embed a batch of texts
// ---------------------------------------------------------------------------
async function embedBatch(texts: string[]): Promise<number[][]> {
  return Promise.all(
    texts.map(async (text) => {
      const res = await client.embeddings({ model: EMBED_MODEL, prompt: text });
      return res.embedding;
    })
  );
}

// ---------------------------------------------------------------------------
// Nearest-neighbour search
// ---------------------------------------------------------------------------
async function findSimilar(query: string, docs: string[], topK = 3): Promise<void> {
  console.log(`\nQuery: "${query}"`);
  console.log("─".repeat(60));

  const [queryVec, ...docVecs] = await embedBatch([query, ...docs]);
  if (!queryVec) return;

  const ranked = docs
    .map((doc, i) => ({
      doc,
      score: cosineSimilarity(queryVec, docVecs[i] ?? []),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);

  ranked.forEach(({ doc, score }, i) => {
    console.log(`  ${i + 1}. [${score.toFixed(4)}] ${doc}`);
  });
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
async function main(): Promise<void> {
  console.log(`Using model: ${EMBED_MODEL}  |  host: ${OLLAMA_HOST}\n`);

  await findSimilar("GPU computing for machine learning", DOCS);
  await findSimilar("running models on my local machine", DOCS);
  await findSimilar("strongly typed programming language", DOCS);
}

main().catch((err) => {
  console.error("Error:", err?.message ?? err);
  console.error("\nIs Ollama running? Try: ./scripts/start_ollama.sh");
  console.error(`Pull the embed model with: ollama pull ${EMBED_MODEL}`);
  process.exit(1);
});
