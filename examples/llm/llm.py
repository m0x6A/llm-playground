# Counter gives us an O(n) word-frequency table from the standard library.
# numpy is the only external dependency — used for all matrix math.
from collections import Counter
import numpy as np

# =============================================================================
# Training corpus
# Three short sentences that share vocabulary so the model can learn
# co-occurrence patterns even at this toy scale.
# =============================================================================
corpus = [
  "the cat sat on the mat",
  "the doc sat on the rug",
  "the cat slept",
]


# =============================================================================
# Step 1 — Tokenisation
# The simplest possible tokeniser: lowercase then split on whitespace.
# Real models use sub-word algorithms (BPE, WordPiece) but the principle is
# the same: turn a raw string into an ordered list of string tokens.
# =============================================================================
def tokenize(text: str) -> list[str]:
    # Lowercase so "The" and "the" map to the same token.
    return text.lower().split()


# =============================================================================
# Step 2 — Vocabulary & lookup tables
# The vocabulary is the complete set of unique tokens the model knows about.
# Every token is assigned a unique integer ID so it can be used as an index
# into arrays (embedding matrix, output logits, etc.).
# =============================================================================
def build_vocab(token_lists: list[list[str]]):
    # Flatten all token lists into one stream and count each word.
    counts = Counter(tok for seq in token_lists for tok in seq)

    # Reserve index 0 for <PAD> (padding) and index 1 for <UNK> (unknown).
    # All real words are then sorted alphabetically for determinism.
    vocab = ["<PAD>", "<UNK>"] + sorted(counts.keys())

    # Forward lookup: string token → integer ID.
    token_to_id = {tok: i for i, tok in enumerate(vocab)}

    # Reverse lookup: integer ID → string token (used when decoding output).
    id_to_token = {i: tok for tok, i in token_to_id.items()}

    return vocab, token_to_id, id_to_token


# =============================================================================
# Step 3 — Encoding (tokens → integer IDs)
# Converts a list of string tokens to a numpy integer array.
# Any token not found in the vocabulary falls back to the <UNK> ID so the
# model never crashes on out-of-vocabulary words.
# =============================================================================
def encode(tokens: list[str], token_to_id: dict) -> np.ndarray:
    unk_id = token_to_id["<UNK>"]
    # dict.get(key, default) returns unk_id for unseen words.
    return np.array([token_to_id.get(t, unk_id) for t in tokens])


# =============================================================================
# Step 4 — Embedding lookup (integer IDs → dense vectors)
# The embedding matrix has one row per vocabulary word, each row being a
# d_model-dimensional float vector that the model learns to represent meaning.
# Integer indexing (embeddings[ids]) is equivalent to a learned lookup table.
# Output shape: (seq_len, d_model)
# =============================================================================
def embed(ids: np.ndarray) -> np.ndarray:
    # NumPy fancy indexing: select rows by integer array, returning a matrix.
    return embeddings[ids]


# =============================================================================
# Step 5 — Positional encoding
# Self-attention is permutation-invariant — it has no built-in notion of order.
# We inject position information by adding a fixed sinusoidal vector to each
# token embedding.  The formula (from "Attention Is All You Need") is:
#
#   PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#   PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#
# Using both sin and cos means every position has a unique signature, and the
# model can extrapolate to unseen sequence lengths.
# =============================================================================
def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    # pos: column vector of position indices  shape (seq_len, 1)
    pos = np.arange(seq_len)[:, None]

    # i: row vector of dimension indices  shape (1, d_model)
    i = np.arange(d_model)[None, :]

    # Frequency decreases geometrically across dimensions.
    # Even dims use a lower frequency (sin), odd dims use the same frequency (cos).
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / d_model)

    # angles[p, k] = p * rate_k  →  shape (seq_len, d_model)
    angles = pos * angle_rates

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles[:, 0::2])   # even dimensions → sine
    pe[:, 1::2] = np.cos(angles[:, 1::2])   # odd  dimensions → cosine
    return pe


def add_positional(x: np.ndarray) -> np.ndarray:
    """Add positional encoding to an embedding matrix in-place semantics."""
    seq_len = x.shape[0]  # number of tokens in this sequence
    # Broadcasting: pe has the same shape as x, so addition is elementwise.
    return x + positional_encoding(seq_len, x.shape[1])


# =============================================================================
# Step 6 — Scaled dot-product self-attention
# The core of the transformer.  Each token produces three vectors:
#   Q (query)  — "what am I looking for?"
#   K (key)    — "what do I contain?"
#   V (value)  — "what do I output if attended to?"
#
# The attention score between token i and token j is:
#   score(i,j) = (Q_i · K_j) / sqrt(d_k)
#
# Dividing by sqrt(d_k) prevents the dot product from growing so large that
# softmax saturates and gradients vanish.
#
# A causal (lower-triangular) mask forces token i to attend only to positions
# ≤ i, making this a decoder (autoregressive) model — exactly what GPT uses.
# =============================================================================
def self_attention(x: np.ndarray):
    # Project input into query, key, value spaces using learned weight matrices.
    # Each projection is a linear transformation: shape stays (seq_len, d_model).
    Q = x @ W_Q   # queries — what each token is searching for
    K = x @ W_K   # keys    — what each token advertises about itself
    V = x @ W_V   # values  — the content each token will contribute

    # Scaling factor: square root of the key dimension.
    dk = K.shape[-1]

    # Compute all pairwise attention scores in one matrix multiply.
    # scores[i, j] = how much token i should attend to token j.
    # Shape: (seq_len, seq_len)
    scores = Q @ K.T / np.sqrt(dk)

    # --- Causal mask ---
    # np.triu with k=1 gives a matrix that is 1 above the main diagonal.
    # Multiplying by -1e9 makes those positions effectively -infinity before
    # softmax, so future tokens receive zero attention weight.
    seq_len = x.shape[0]
    mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
    scores = scores + mask

    # --- Softmax (numerically stable) ---
    # Subtract the row maximum before exp to prevent overflow (the max cancels
    # out in the division, so this doesn't change the mathematical result).
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = weights / weights.sum(axis=-1, keepdims=True)  # (seq_len, seq_len)

    # Each output token is a weighted mixture of Value vectors.
    # Token i's output = sum over j of (weight[i,j] * V[j])
    out = weights @ V   # (seq_len, d_model)
    return out, weights  # also return weights for inspection/visualisation


# =============================================================================
# Step 7 — Position-wise feed-forward network (FFN)
# After attention mixes information across positions, the FFN applies the
# same two-layer MLP independently to every position.  This is where most of
# the model's "knowledge" is stored.
#
# Architecture: Linear → ReLU → Linear
#   x  (d_model=8)  →  hidden (16)  →  out (d_model=8)
#
# The expansion ratio (here 2×) is typically 4× in large models.
# =============================================================================
def feedforward(x: np.ndarray) -> np.ndarray:
    # First linear layer expands to a larger hidden dimension.
    # np.maximum(0, ...) is ReLU — zeroes out negative activations.
    h = np.maximum(0, x @ W1 + b1)   # (seq_len, 16)

    # Second linear layer projects back down to d_model.
    out = h @ W2 + b2                 # (seq_len, d_model)
    return out


# =============================================================================
# Step 8 — Transformer block (one layer)
# A single transformer layer combines attention and FFN with residual
# connections around each sub-layer.
#
# Residual connections (x = x + sublayer(x)) serve two purposes:
#   1. They give the gradient a direct path backward through any depth,
#      making very deep networks trainable.
#   2. They allow each sub-layer to learn a small *correction* to its input
#      rather than a full transformation — easier to optimise.
#
# Real transformers also apply Layer Normalisation before each sub-layer
# ("Pre-LN"), omitted here for simplicity.
# =============================================================================
def transformer_block(x: np.ndarray):
    # --- Sub-layer 1: self-attention + residual ---
    attn_out, weights = self_attention(x)
    x = x + attn_out   # residual connection keeps the original signal intact

    # --- Sub-layer 2: feed-forward + residual ---
    ff_out = feedforward(x)
    x = x + ff_out     # second residual connection

    return x, weights


# =============================================================================
# Step 9 — Language model head (hidden state → vocabulary logits)
# After the transformer block, we have a contextualised vector for every
# position.  To predict the *next* token we only care about the *last*
# position: it has attended to all previous tokens through the causal mask
# and therefore carries the full left-context summary.
#
# The output projection W_out maps from d_model to V (vocab size), giving
# one unnormalised score (logit) per vocabulary word.
# =============================================================================
def predict_next_token_logits(x: np.ndarray) -> np.ndarray:
    h_last = x[-1]                      # last position's hidden state (d_model,)
    logits = h_last @ W_out + b_out     # (V,) — one score per word in vocab
    return logits


# =============================================================================
# Step 10 — Softmax
# Converts raw logits into a proper probability distribution over the vocab.
# We subtract the max for numerical stability: exp(x - max(x)) never overflows
# because the largest value becomes exp(0) = 1.
# =============================================================================
def softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits - np.max(logits))   # shifted exp — numerically safe
    return exps / np.sum(exps)               # normalise so all probs sum to 1


# =============================================================================
# Initialisation — build vocabulary from the corpus
# =============================================================================

# Tokenise every sentence in the corpus into a list of word lists.
tokens = [tokenize(s) for s in corpus]

# Build vocab and both lookup tables from the tokenised corpus.
vocab, token_to_id, id_to_token = build_vocab(tokens)

# =============================================================================
# Hyperparameters & random weight initialisation
# In a real model these weights would be *trained* via gradient descent.
# Here they are random (tiny values so outputs don't explode) to demonstrate
# the forward-pass data flow without any training loop.
# =============================================================================

# d_model: the width of every vector throughout the network.
# Larger d_model = more capacity but more compute.  GPT-2 small uses 768.
d_model = 8

# Fix the random seed so results are reproducible across runs.
np.random.seed(0)

# V: vocabulary size — one row in the embedding matrix per word.
V = len(vocab)

# Embedding matrix: shape (V, d_model).  Each row is a token's learnable vector.
# Small initial values (~0.01) prevent the network from saturating on the first pass.
embeddings = np.random.randn(V, d_model) * 0.01

# --- Attention weight matrices (d_model × d_model each) ---
# W_Q, W_K, W_V project the input into separate query, key, value spaces.
W_Q = np.random.randn(d_model, d_model) * 0.01
W_K = np.random.randn(d_model, d_model) * 0.01
W_V = np.random.randn(d_model, d_model) * 0.01

# --- Feed-forward network weights ---
# W1/b1: first layer expands d_model (8) → hidden (16)
W1 = np.random.randn(d_model, 16) * 0.01
b1 = np.zeros(16)
# W2/b2: second layer contracts hidden (16) → d_model (8)
W2 = np.random.randn(16, d_model) * 0.01
b2 = np.zeros(d_model)

# --- Language model head weights ---
# Maps the final hidden state (d_model,) to vocab logits (V,).
W_out = np.random.randn(d_model, V) * 0.01
b_out = np.zeros(V)

# =============================================================================
# Forward pass — predict the next token for a given text prefix
# =============================================================================

prefix = "the cat sat on"

# 1. Tokenise the prefix string into a list of words.
# 2. Encode each word to its integer ID (unknown words → <UNK>).
ids = encode(tokenize(prefix), token_to_id)   # e.g. [2, 5, 9, 7]

# 3. Look up each ID in the embedding matrix to get a matrix of shape
#    (seq_len, d_model) — one dense vector per token.
x = embed(ids)

# 4. Add sinusoidal positional encodings so the model knows token order.
x = add_positional(x)

# 5. Run the single transformer block: attention + FFN + residuals.
#    attn_weights[i, j] tells us how much token i attended to token j.
x, attn_weights = transformer_block(x)

# 6. Project the last position's hidden state to a score for each vocab word.
logits = predict_next_token_logits(x)

# 7. Convert logits to probabilities with softmax.
probs = softmax(logits)

# 8. Greedily pick the highest-probability token as the predicted next word.
top_id = np.argmax(probs)
print("Next token:", id_to_token[top_id])
