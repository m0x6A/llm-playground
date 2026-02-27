# Counter gives us an O(n) word-frequency table from the standard library.
# PyTorch replaces NumPy for all tensor math and provides automatic
# differentiation (autograd) — no manual backward pass needed.
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# Device selection
# torch.cuda.is_available() returns True when CUDA *or* ROCm (via HIP) is
# present.  If no GPU is found we fall back to CPU transparently — the rest
# of the code never needs to change.
# =============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}"
      + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

# =============================================================================
# Training corpus
# Thirteen short sentences that share vocabulary so the model can learn
# word co-occurrence patterns even at this toy scale.
# =============================================================================
corpus = [
    "the cat sat on the mat",
    "the doc sat on the rug",
    "the cat slept",
    "the dog slept",
    "the cat and the dog are friends",
    "the mat is on the floor",
    "the rug is on the floor",
    "the dog sat on the mat",
    "the doc and the cat are friends",
    "the cat is on the rug",
    "the dog is on the floor",
    "the mat and the rug are on the floor",
    "the cat and the dog sat on the floor",
]


# =============================================================================
# Step 1 — Tokenisation
# Lowercase + split on whitespace.  Real models use sub-word algorithms
# (BPE, WordPiece) but the principle is identical.
# =============================================================================
def tokenize(text: str) -> list[str]:
    # Lowercase so "The" and "the" map to the same token.
    return text.lower().split()

# =============================================================================
# Step 1.5 - BPE tokenisation (optional)
# Custom BPE implementation.  Not used in this example since the corpus is small and
# the simple whitespace tokenisation is sufficient, but included here for completeness.
# ==============================================================================

# merges 
 
#bpe representation

# =============================================================================
# Step 2 — Vocabulary & lookup tables
# The vocabulary maps every unique word to an integer ID.
#   <PAD> (0) — padding placeholder for variable-length batches
#   <UNK> (1) — any word not seen during training maps here
# =============================================================================
def build_vocab(token_lists: list[list[str]]):
    counts = Counter(tok for seq in token_lists for tok in seq)
    vocab = ["<PAD>", "<UNK>"] + sorted(counts.keys())
    token_to_id = {tok: i for i, tok in enumerate(vocab)}
    id_to_token = {i: tok for tok, i in token_to_id.items()}
    return vocab, token_to_id, id_to_token


# =============================================================================
# Step 3 — Encoding (tokens → integer IDs)
# Returns a 1-D LongTensor so it can be passed directly to nn.Embedding.
# Unknown words silently map to <UNK>.
# =============================================================================
def encode(tokens: list[str], token_to_id: dict) -> torch.Tensor:
    unk_id = token_to_id["<UNK>"]
    ids = [token_to_id.get(t, unk_id) for t in tokens]
    # LongTensor required by nn.Embedding; move straight to the target device.
    return torch.tensor(ids, dtype=torch.long, device=device)


# =============================================================================
# Step 4 — Positional encoding (precomputed, stored as a buffer)
# Self-attention has no built-in sense of order, so we add a fixed sinusoidal
# vector to each embedding.  Formula from "Attention Is All You Need":
#
#   PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#   PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#
# Using sin for even dims and cos for odd dims gives every position a unique
# fingerprint while being smooth enough for the model to generalise.
# =============================================================================
def make_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    pos   = torch.arange(max_len, dtype=torch.float).unsqueeze(1)   # (max_len, 1)
    dim_i = torch.arange(d_model, dtype=torch.float).unsqueeze(0)   # (1, d_model)

    # Frequency decreases geometrically — slow variation for small i,
    # fast variation for large i, so every (position, dimension) pair is unique.
    angle_rates = 1.0 / torch.pow(10000, (2 * (dim_i // 2)) / d_model)
    angles = pos * angle_rates                                       # (max_len, d_model)

    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(angles[:, 0::2])   # even dimensions → sine
    pe[:, 1::2] = torch.cos(angles[:, 1::2])   # odd  dimensions → cosine
    return pe  # shape (max_len, d_model)


# =============================================================================
# Step 5 — Transformer model (nn.Module)
#
# Wrapping everything in nn.Module gives us:
#   • Automatic parameter registration (model.parameters() lists them all)
#   • .to(device) moves every parameter to GPU/CPU in one call
#   • autograd tracks every operation on Parameters so .backward() works
#
# Architecture (identical to the NumPy version):
#   Embedding + positional encoding
#   → Self-attention (causal mask) + residual
#   → Feed-forward MLP (ReLU, 2× expansion) + residual
#   → Linear head → logits over vocab
# =============================================================================
class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, ffn_hidden: int, max_len: int = 64):
        super().__init__()

        # --- Embedding table ---
        # nn.Embedding is a learnable matrix of shape (vocab_size, d_model).
        # Internally it does the same integer-index row lookup we wrote manually.
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

        # --- Positional encoding ---
        # Not a learnable Parameter — registered as a buffer so it moves to
        # the correct device with .to(device) but is excluded from optimiser.
        pe = make_positional_encoding(max_len, d_model)
        self.register_buffer("pe", pe)

        # --- Attention projections ---
        # nn.Linear(in, out, bias=False) is equivalent to x @ W.T.
        # We use bias=False to match the NumPy version (Q/K/V had no bias).
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)

        # --- Feed-forward network ---
        # Linear → ReLU → Linear.  Expansion ratio = ffn_hidden / d_model.
        self.ff1 = nn.Linear(d_model, ffn_hidden)
        self.ff2 = nn.Linear(ffn_hidden, d_model)

        # --- Language model head ---
        # Projects the final hidden state (d_model,) to one logit per vocab word.
        self.lm_head = nn.Linear(d_model, vocab_size)

    # --------------------------------------------------------------------------
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """
        ids  : LongTensor of shape (seq_len,)
        returns: logits FloatTensor of shape (vocab_size,)  — scores for next token
        """
        seq_len = ids.shape[0]

        # Step 4a: look up token embeddings  →  (seq_len, d_model)
        x = self.embedding(ids)

        # Step 4b: add positional encodings (slice pe to actual seq length)
        # self.pe is on the same device as the model parameters.
        x = x + self.pe[:seq_len]

        # ------------------------------------------------------------------
        # Step 6: Scaled dot-product self-attention
        # ------------------------------------------------------------------
        Q = self.W_Q(x)   # (seq_len, d_model)
        K = self.W_K(x)
        V = self.W_V(x)

        dk = K.shape[-1]

        # All pairwise scores: how much each token attends to every other.
        # Shape: (seq_len, seq_len)
        scores = Q @ K.T / dk ** 0.5

        # Causal mask: positions above the diagonal are set to -inf so
        # softmax drives them to 0 — token i cannot see token j > i.
        # torch.triu with diagonal=1 selects the strict upper triangle.
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=ids.device),
            diagonal=1,
        )
        scores = scores + causal_mask

        # Softmax over the key dimension: rows sum to 1.
        # F.softmax is numerically stable (subtracts max internally).
        attn_weights = F.softmax(scores, dim=-1)   # (seq_len, seq_len)

        # Weighted mix of Value vectors — the attention output.
        attn_out = attn_weights @ V                # (seq_len, d_model)

        # Residual connection 1: preserves the original embedding signal.
        x = x + attn_out

        # ------------------------------------------------------------------
        # Step 7: Position-wise feed-forward network
        # ------------------------------------------------------------------
        # F.relu is the ReLU activation — zeroes negative pre-activations.
        h = F.relu(self.ff1(x))    # expand:   (seq_len, ffn_hidden)
        ff_out = self.ff2(h)       # contract: (seq_len, d_model)

        # Residual connection 2.
        x = x + ff_out

        # ------------------------------------------------------------------
        # Step 9: Language model head — only the last position matters
        # ------------------------------------------------------------------
        # x[-1] is the final token's contextualised hidden state; it has
        # attended to all previous tokens and summarises the whole prefix.
        logits = self.lm_head(x[-1])   # (vocab_size,)
        return logits


# =============================================================================
# Step 13 — Training loop
#
# Key differences from the NumPy version:
#   • No manual backward pass — loss.backward() calls autograd.
#   • torch.optim.Adam instead of plain SGD: Adam maintains per-parameter
#     momentum and adapts the learning rate, converging much faster.
#   • torch.nn.utils.clip_grad_norm_ clips after .backward() but before
#     .step(), the standard PyTorch gradient-clipping idiom.
#   • Everything (model, tensors) lives on `device` — GPU if available.
# =============================================================================
def train(model: TinyTransformer, examples: list, n_epochs: int = 500,
          lr: float = 1e-3, clip: float = 1.0) -> None:

    # Adam: adaptive moment estimation — adjusts lr per parameter using
    # exponential moving averages of gradients and squared gradients.
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"Training on {len(examples)} examples for {n_epochs} epochs "
          f"(device: {device})...")

    for epoch in range(1, n_epochs + 1):
        total_loss = 0.0

        # Shuffle example order each epoch to avoid memorising sequence.
        perm = torch.randperm(len(examples))

        for idx in perm.tolist():
            input_ids, target_id = examples[idx]

            # --- Forward pass ---
            # autograd records every operation on tensors that require grad.
            logits = model(input_ids)   # (vocab_size,)

            # Cross-entropy loss = -log(softmax(logits)[target]).
            # F.cross_entropy expects (N, C) or (C,) logits + scalar target.
            loss = F.cross_entropy(logits.unsqueeze(0), target_id.unsqueeze(0))

            # --- Backward pass ---
            optimiser.zero_grad()   # clear gradients from previous step
            loss.backward()         # compute ∂loss/∂param for every parameter

            # Clip the global gradient norm to prevent exploding gradients.
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

            # --- Parameter update ---
            optimiser.step()        # weight -= lr * adaptive_grad

            total_loss += loss.item()

        if epoch % 50 == 0:
            print(f"  Epoch {epoch:4d}/{n_epochs}  avg loss: {total_loss/len(examples):.4f}")

    print("Training complete.\n")


# =============================================================================
# Initialisation
# =============================================================================

# Tokenise corpus and build vocabulary.
tokens_list = [tokenize(s) for s in corpus]
vocab, token_to_id, id_to_token = build_vocab(tokens_list)

# Hyperparameters.
d_model    = 32   # hidden width — more capacity than the NumPy version
ffn_hidden = 64   # FFN expansion (2× d_model)
V          = len(vocab)

# Seed for reproducibility.
torch.manual_seed(0)

# Instantiate model and move all parameters + buffers to the target device.
model = TinyTransformer(V, d_model, ffn_hidden).to(device)

print(f"Vocabulary size : {V}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Build (input_ids, target_id) training pairs.
# "the cat sat" →  ([the] → cat),  ([the, cat] → sat),  ([the, cat, sat] → on)
examples = []
for sentence_tokens in tokens_list:
    ids_full = encode(sentence_tokens, token_to_id)
    for t in range(1, len(ids_full)):
        examples.append((ids_full[:t], ids_full[t]))

# =============================================================================
# Train
# =============================================================================
train(model, examples, n_epochs=500, lr=1e-3, clip=1.0)

# =============================================================================
# Inference — predict the next token for a user-supplied prefix
# =============================================================================
model.eval()   # disables dropout / batch-norm updates (good practice even
               # though this tiny model has neither)

default_prefix = "the cat sat on"
user_input = input(f"Enter a prefix (default: \"{default_prefix}\"): ").strip()
prefix = user_input if user_input else default_prefix

# Encode, run forward pass (no gradient tracking needed at inference).
ids = encode(tokenize(prefix), token_to_id)

with torch.no_grad():
    # torch.no_grad() skips building the autograd graph — faster and uses
    # less memory when we only need the output, not gradients.
    logits = model(ids)          # (vocab_size,)
    probs  = F.softmax(logits, dim=-1)  # (vocab_size,)

# Show top-3 predictions.
top3 = torch.topk(probs, 3)
print(f"\nPrefix: \"{prefix}\"")
print("Top predictions:")
for prob, tok_id in zip(top3.values.tolist(), top3.indices.tolist()):
    print(f"  {id_to_token[tok_id]:<12s}  {prob*100:.1f}%")


# =============================================================================
# Training corpus
# Three short sentences that share vocabulary so the model can learn
# co-occurrence patterns even at this toy scale.
# =============================================================================
corpus = [
  "the cat sat on the mat",
  "the doc sat on the rug",
  "the cat slept",
  "the dog slept",
  "the cat and the dog are friends",
  "the mat is on the floor",
  "the rug is on the floor",
  "the dog sat on the mat",
  "the doc and the cat are friends",
  "the cat is on the rug",
  "the dog is on the floor",
  "the mat and the rug are on the floor",
  "the cat and the dog sat on the floor",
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
# Step 11 — Forward pass with cache
# Identical maths to the functions above, but every intermediate value is
# saved in a dict so the backward pass can reuse them without recomputing.
# This is the standard "store activations on the forward pass" pattern used
# by every autograd framework (PyTorch, JAX, etc.) under the hood.
# =============================================================================
def forward_with_cache(ids: np.ndarray):
    x0 = embeddings[ids]                            # (seq_len, d_model) raw embeddings
    x1 = add_positional(x0)                         # + positional signal

    # Self-attention internals (saved for backprop)
    Q = x1 @ W_Q
    K = x1 @ W_K
    V_proj = x1 @ W_V
    dk = K.shape[-1]
    scores = Q @ K.T / np.sqrt(dk)
    seq_len = x1.shape[0]
    mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
    scores_masked = scores + mask
    w_exp = np.exp(scores_masked - scores_masked.max(axis=-1, keepdims=True))
    attn_weights = w_exp / w_exp.sum(axis=-1, keepdims=True)
    attn_out = attn_weights @ V_proj

    x2 = x1 + attn_out                              # residual 1

    # FFN internals (saved for backprop)
    h_pre = x2 @ W1 + b1                            # pre-ReLU activations
    h = np.maximum(0, h_pre)                        # ReLU
    ff_out = h @ W2 + b2

    x3 = x2 + ff_out                                # residual 2

    h_last = x3[-1]                                 # last-position hidden state
    logits = h_last @ W_out + b_out                 # (V,)
    probs = softmax(logits)                         # (V,) sums to 1

    # Bundle everything the backward pass will need.
    cache = dict(
        ids=ids, x0=x0, x1=x1,
        Q=Q, K=K, V=V_proj,
        attn_weights=attn_weights,
        x2=x2, h_pre=h_pre, h=h,
        x3=x3, h_last=h_last,
    )
    return logits, probs, cache


# =============================================================================
# Step 12 — Backward pass (manual backpropagation)
# We hand-derive the gradient of the cross-entropy loss with respect to every
# learnable parameter by applying the chain rule layer by layer in reverse.
#
# Key identities used:
#   • softmax + cross-entropy combined gradient: d_logits = probs − one_hot(y)
#   • linear layer  y = xW + b:  d_x = d_y @ W.T,  d_W = x.T @ d_y
#   • ReLU gate:  d_x = d_y * (x > 0)
#   • row-softmax:  d_s = w * (d_w − sum(d_w * w, keepdims))
#   • embedding lookup (scatter-add): d_E[id] += d_x for each token
# =============================================================================
def backward(probs: np.ndarray, target_id: int, cache: dict) -> dict:
    # --- Language model head ---
    # Combined gradient of cross-entropy loss through softmax:
    # d_logits[i] = probs[i] − 1 if i == target else probs[i]
    d_logits = probs.copy()                          # (V,)
    d_logits[target_id] -= 1.0

    d_W_out = cache['h_last'][:, None] @ d_logits[None, :]  # outer product → (d_model, V)
    d_b_out = d_logits.copy()                                # (V,)
    d_h_last = d_logits @ W_out.T                            # (d_model,)

    # Only the last position contributed to the loss; all earlier positions
    # receive zero gradient from the output layer.
    d_x3 = np.zeros_like(cache['x3'])
    d_x3[-1] = d_h_last

    # --- Residual 2: x3 = x2 + ff_out → both branches receive d_x3 ---
    d_ff_out = d_x3.copy()
    d_x2 = d_x3.copy()                              # residual pass-through

    # --- FFN backward ---
    d_W2 = cache['h'].T @ d_ff_out                  # (16, d_model)
    d_b2 = d_ff_out.sum(axis=0)                     # (d_model,)
    d_h  = d_ff_out @ W2.T                          # (seq_len, 16)
    d_h_pre = d_h * (cache['h_pre'] > 0)            # ReLU gate: zero where pre-act ≤ 0
    d_W1 = cache['x2'].T @ d_h_pre                  # (d_model, 16)
    d_b1 = d_h_pre.sum(axis=0)                      # (16,)
    d_x2 += d_h_pre @ W1.T                          # accumulate FFN's contribution

    # --- Residual 1: x2 = x1 + attn_out → both branches receive d_x2 ---
    d_attn_out = d_x2.copy()
    d_x1 = d_x2.copy()                              # residual pass-through

    # --- Self-attention backward ---
    # attn_out = weights @ V  →  d_V and d_weights
    d_V       = cache['attn_weights'].T @ d_attn_out   # (seq_len, d_model)
    d_weights = d_attn_out @ cache['V'].T              # (seq_len, seq_len)

    # Row-wise softmax backward:
    # d_score[i] = w[i] * (d_w[i] − dot(d_w[i], w[i]))
    w = cache['attn_weights']
    d_scores = w * (d_weights - (d_weights * w).sum(axis=-1, keepdims=True))
    d_scores /= np.sqrt(cache['K'].shape[-1])        # undo the sqrt(dk) scaling

    # scores = Q @ K.T / sqrt(dk)
    d_Q = d_scores   @ cache['K']                    # (seq_len, d_model)
    d_K = d_scores.T @ cache['Q']                    # (seq_len, d_model)

    d_W_Q = cache['x1'].T @ d_Q                      # (d_model, d_model)
    d_W_K = cache['x1'].T @ d_K
    d_W_V = cache['x1'].T @ d_V

    # Gradient back into x1 from all three projections
    d_x1 += d_Q @ W_Q.T + d_K @ W_K.T + d_V @ W_V.T

    # --- Positional encoding has no learnable params → d_x0 = d_x1 ---
    d_x0 = d_x1

    # --- Embedding lookup (scatter-add) ---
    # Each input position t contributed embeddings[ids[t]] to x0[t].
    # Accumulate the gradient into the corresponding embedding rows.
    d_embeddings = np.zeros_like(embeddings)
    for t, token_id in enumerate(cache['ids']):
        d_embeddings[token_id] += d_x0[t]

    return dict(
        embeddings=d_embeddings,
        W_Q=d_W_Q, W_K=d_W_K, W_V=d_W_V,
        W1=d_W1,   b1=d_b1,
        W2=d_W2,   b2=d_b2,
        W_out=d_W_out, b_out=d_b_out,
    )


# =============================================================================
# Step 13 — Training loop
# For every sentence in the corpus we generate (prefix → next_token) examples
# and improve the weights via stochastic gradient descent (SGD):
#
#   weight -= learning_rate * gradient
#
# One full pass over all examples is called an *epoch*.  We repeat for many
# epochs until the loss (average negative log-probability of the correct
# token) stops decreasing.
# =============================================================================
def train(n_epochs: int = 500, lr: float = 0.01, clip: float = 1.0) -> None:
    # Declare globals so Python knows we're updating the module-level weights.
    global embeddings, W_Q, W_K, W_V, W1, b1, W2, b2, W_out, b_out

    # Build all (input_ids, target_id) training pairs from the corpus.
    # E.g. "the cat sat" generates:
    #   ([the]         → cat)
    #   ([the, cat]    → sat)
    examples = []
    for sentence_tokens in tokens:
        ids_full = encode(sentence_tokens, token_to_id)
        for t in range(1, len(ids_full)):
            examples.append((ids_full[:t], int(ids_full[t])))

    print(f"Training on {len(examples)} examples for {n_epochs} epochs...")

    for epoch in range(1, n_epochs + 1):
        total_loss = 0.0

        # Shuffle so the model doesn't memorise example order.
        indices = np.random.permutation(len(examples))

        for idx in indices:
            input_ids, target_id = examples[idx]

            # Forward: compute probabilities and cache intermediates.
            _, probs, cache = forward_with_cache(input_ids)

            # Loss: negative log-probability of the correct next token.
            # Adding 1e-9 avoids log(0) if a prob rounds to zero.
            total_loss += -np.log(probs[target_id] + 1e-9)

            # Backward: compute gradients via chain rule.
            grads = backward(probs, target_id, cache)

            # --- Gradient clipping ---
            # If the global gradient norm exceeds `clip`, scale all gradients
            # down uniformly.  This prevents a single bad example from sending
            # the weights to NaN (exploding gradients).
            all_grads = list(grads.values())
            global_norm = np.sqrt(sum(np.sum(g ** 2) for g in all_grads))
            if global_norm > clip:
                scale = clip / (global_norm + 1e-9)
                grads = {k: v * scale for k, v in grads.items()}

            # SGD update: nudge every weight in the direction that reduces loss.
            embeddings -= lr * grads['embeddings']
            W_Q        -= lr * grads['W_Q']
            W_K        -= lr * grads['W_K']
            W_V        -= lr * grads['W_V']
            W1         -= lr * grads['W1']
            b1         -= lr * grads['b1']
            W2         -= lr * grads['W2']
            b2         -= lr * grads['b2']
            W_out      -= lr * grads['W_out']
            b_out      -= lr * grads['b_out']

        # Print progress every 50 epochs.
        if epoch % 50 == 0:
            avg_loss = total_loss / len(examples)
            print(f"  Epoch {epoch:4d}/{n_epochs}  avg loss: {avg_loss:.4f}")

    print("Training complete.\n")


# =============================================================================
# Initialisation — build vocabulary from the corpus
# =============================================================================

# Tokenise every sentence in the corpus into a list of word lists.
tokens = [tokenize(s) for s in corpus]

# Build vocab and both lookup tables from the tokenised corpus.
vocab, token_to_id, id_to_token = build_vocab(tokens)

# =============================================================================
# Hyperparameters & weight initialisation
# Weights start as small random values (~0.01) to break symmetry without
# saturating activations.  The training loop will update them from here.
# =============================================================================

# d_model: the width of every vector throughout the network.
# Larger d_model = more capacity but more compute.  GPT-2 small uses 768.
d_model = 16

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
# W1/b1: first layer expands d_model (16) → hidden (32)
W1 = np.random.randn(d_model, 32) * 0.01
b1 = np.zeros(32)
# W2/b2: second layer contracts hidden (32) → d_model (16)
W2 = np.random.randn(32, d_model) * 0.01
b2 = np.zeros(d_model)

# --- Language model head weights ---
# Maps the final hidden state (d_model,) to vocab logits (V,).
W_out = np.random.randn(d_model, V) * 0.01
b_out = np.zeros(V)

# =============================================================================
# Train the model on the corpus before doing inference
# =============================================================================
train(n_epochs=500, lr=0.01, clip=1.0)

# =============================================================================
# Inference — predict the next token for a user-supplied prefix
# =============================================================================

# Prompt the user for a text prefix; fall back to a default if they just
# press Enter so the script always has something to work with.
default_prefix = "the cat sat on"
user_input = input(f"Enter a prefix (default: \"{default_prefix}\"): ").strip()
prefix = user_input if user_input else default_prefix

# 1. Tokenise the prefix string into a list of words.
# 2. Encode each word to its integer ID (unknown words → <UNK>).
ids = encode(tokenize(prefix), token_to_id)   # e.g. [2, 5, 9, 7]

# 3. Look up each ID in the embedding matrix to get a matrix of shape
#    (seq_len, d_model) — one dense vector per token.
x = embed(ids)

# 4. Add sinusoidal positional encodings so the model knows token order.
x = add_positional(x)

# 5. Run the full forward pass (uses trained weights now).
#    We reuse forward_with_cache which returns probs directly.
_, probs, _ = forward_with_cache(ids)

# 6. Show the top-3 predictions with their probabilities so the user can see
#    that the model assigns meaningfully different scores after training.
top3 = np.argsort(probs)[::-1][:3]
print(f"\nPrefix: \"{prefix}\"")
print("Top predictions:")
for rank, tok_id in enumerate(top3, 1):
    print(f"  {rank}. {id_to_token[tok_id]:<12s}  {probs[tok_id]*100:.1f}%")
