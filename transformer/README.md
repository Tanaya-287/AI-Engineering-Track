# Minimal Transformer from Scratch

A clean, well-commented implementation of the **Transformer attention mechanism** using pure **PyTorch** (and NumPy for the reference implementation). No high-level wrappers like `nn.MultiheadAttention` — every line is written by hand so you can trace exactly what happens.

---

## Files

| File | Purpose |
|------|---------|
| `attention.py` | All components — attention, encoder, utilities |
| `demo.py` | Smoke-tests + ASCII attention heatmaps |
| `requirements.txt` | Dependencies |

---

## Components

### 1. `scaled_dot_product_attention` — *The core formula*

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

| Part | Intuition |
|------|-----------|
| **Q (Query)** | "What am I looking for?" |
| **K (Key)** | "What do I offer to queries?" |
| **V (Value)** | "What information do I carry?" |
| **√d_k scaling** | Prevents dot-products from growing so large that softmax saturates |
| **Softmax** | Converts raw scores into a probability distribution over positions |
| **Masking** | Sets future-position scores to -∞ for causal (autoregressive) attention |

Both a **PyTorch** and a pure **NumPy** version are provided.

---

### 2. `MultiHeadAttention` — *Parallel specialised attention*

Instead of one big attention, the model runs `num_heads` smaller attentions in parallel, each looking at the sequence from a different learned perspective.

```
MultiHead(Q,K,V) = Concat(head₁, …, headₕ) · Wₒ
where headᵢ = Attention(Q·Wᵢᵠ, K·Wᵢᴷ, V·Wᵢⱽ)
```

- Each head gets its own `Wq`, `Wk`, `Wv` projection of dimension `d_k = d_model / num_heads`.
- Heads are computed simultaneously by reshaping tensors (no Python loop).
- Results are concatenated then projected back to `d_model` via `Wo`.

**Why multiple heads?** One head might learn subject–verb agreement, another coreference, another local word order — all simultaneously.

---

### 3. `FeedForward` — *Position-wise MLP*

```
FFN(x) = GELU( x·W₁ + b₁ ) · W₂ + b₂
```

Applied **identically and independently** to every position after attention. The inner dimension (`d_ff`) is typically `4 × d_model`, giving the model capacity to store factual knowledge and non-linear transformations that attention alone cannot express.

---

### 4. `PositionalEncoding` — *Where am I in the sequence?*

Self-attention is **permutation-equivariant** — without extra information, `[A, B, C]` looks the same as `[C, A, B]`. Positional encoding solves this by adding a unique signal to each position:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each dimension oscillates at a different frequency — from very fast (high-freq) to very slow (low-freq) — giving a unique fingerprint for every position. No learnable parameters; registered as a `buffer`.

---

### 5. `TransformerEncoderBlock` — *One layer*

```
x  ←  LayerNorm( x + Dropout( MultiHeadAttention(x, x, x) ) )
x  ←  LayerNorm( x + Dropout( FeedForward(x) ) )
```

Key design choices:
- **Residual connections** (`x + sublayer(x)`) let gradients flow directly, enabling very deep networks.
- **LayerNorm** stabilises training by normalising each token's representation across the feature dimension.
- **Pre-norm vs post-norm**: this implementation uses *post-norm* (original paper); modern GPT-style models use *pre-norm* for stability.

---

### 6. `TransformerEncoder` — *Full stack*

```
tokens → Embedding → PositionalEncoding → [Block × N] → LayerNorm → hidden states
```

Stacks `N` encoder blocks. The final output is a contextualised representation for every input token, useful for classification, NER, Q&A, etc.

---

### 7. `make_causal_mask` — *Autoregressive masking*

Generates an upper-triangular boolean mask. When applied, position `i` can only attend to positions `≤ i`. Essential for decoder / language-modelling setups so the model cannot "cheat" by looking at future tokens during training.

---

## Architecture Diagram

```
Input Tokens
     │
     ▼
┌─────────────┐
│  Embedding  │  (vocab_size → d_model)
└─────────────┘
     │
     ▼
┌──────────────────────┐
│  Positional Encoding │  (sinusoidal, fixed)
└──────────────────────┘
     │
     ▼  ×N layers
┌────────────────────────────────────────┐
│  TransformerEncoderBlock               │
│  ┌──────────────────────────────────┐  │
│  │    Multi-Head Self-Attention     │  │
│  │  Q ←┐    K ←┤    V ←┘          │  │
│  │     └──────┘                    │  │
│  │  softmax(QKᵀ/√dₖ) · V          │  │
│  └──────────────────────────────────┘  │
│             + residual                 │
│          LayerNorm                     │
│  ┌──────────────────────────────────┐  │
│  │  Position-wise Feed-Forward      │  │
│  │  Linear → GELU → Linear         │  │
│  └──────────────────────────────────┘  │
│             + residual                 │
│          LayerNorm                     │
└────────────────────────────────────────┘
     │
     ▼
 Hidden States  (batch, seq, d_model)
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run demo (tests + ASCII attention heatmaps)
python demo.py
```

### Use as a library

```python
import torch
from attention import TransformerEncoder, make_causal_mask

model = TransformerEncoder(
    vocab_size = 10_000,
    d_model    = 256,
    num_heads  = 8,
    num_layers = 4,
    d_ff       = 1024,
)

tokens = torch.randint(0, 10_000, (2, 32))          # (batch=2, seq=32)
hidden, attn_weights = model(tokens)                  # (2, 32, 256)
print(hidden.shape)                                   # torch.Size([2, 32, 256])

# Causal masking (decoder / LM style)
mask = make_causal_mask(32, device=tokens.device)
hidden_causal, _ = model(tokens, mask=mask)
```

---

## Hyperparameter Guide

| Hyperparameter | Typical Value | Effect |
|----------------|--------------|--------|
| `d_model` | 64 – 1024 | Representation capacity; compute grows as O(d²) |
| `num_heads` | 4 – 16 | More heads = more diverse attention patterns |
| `d_k = d_model/heads` | 32 – 64 | Per-head dimension; keep ≥ 16 |
| `d_ff` | 4 × d_model | FFN capacity; dominant parameter cost |
| `num_layers` | 2 – 12 | Depth; each layer refines representations |
| `dropout` | 0.1 | Regularisation; reduce for tiny datasets |

---