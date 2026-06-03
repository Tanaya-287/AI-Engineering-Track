"""
attention.py
============
Minimal Transformer — Attention Mechanism from Scratch
Uses only PyTorch (no high-level abstractions like nn.MultiheadAttention).

Components implemented:
  - Scaled Dot-Product Attention
  - Multi-Head Attention
  - Position-wise Feed-Forward Network
  - Positional Encoding
  - Transformer Encoder Block
  - Transformer Encoder (stack of blocks)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Scaled Dot-Product Attention
# ---------------------------------------------------------------------------

def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

    Args:
        Q : (batch, heads, seq_q, d_k)  — Query matrix
        K : (batch, heads, seq_k, d_k)  — Key matrix
        V : (batch, heads, seq_k, d_v)  — Value matrix
        mask: optional boolean mask (True = positions to IGNORE)

    Returns:
        output  : (batch, heads, seq_q, d_v)  — attended values
        weights : (batch, heads, seq_q, seq_k) — attention weights
    """
    d_k = Q.size(-1)                          # head dimension
    # Raw attention scores: Q · K^T, scaled to prevent vanishing gradients
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # Replace masked positions with -inf so softmax gives ~0 probability
        scores = scores.masked_fill(mask, float("-inf"))

    # Softmax over the key dimension → probability distribution over positions
    weights = F.softmax(scores, dim=-1)

    # Weighted sum of value vectors
    output = torch.matmul(weights, V)
    return output, weights


# ---------------------------------------------------------------------------
# 2. Multi-Head Attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """
    Splits Q/K/V into `num_heads` parallel attention heads, runs scaled
    dot-product attention independently on each, then concatenates and
    projects back to d_model.

    This lets each head specialise: one might learn syntactic relationships,
    another coreference, another positional proximity, etc.

    Args:
        d_model   : total embedding dimension (must be divisible by num_heads)
        num_heads : number of parallel attention heads
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads          # dimension per head

        # Linear projections for Q, K, V and the final output
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape (batch, seq, d_model) → (batch, heads, seq, d_k)"""
        B, S, _ = x.shape
        x = x.view(B, S, self.num_heads, self.d_k)
        return x.transpose(1, 2)                 # → (B, heads, S, d_k)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape (batch, heads, seq, d_k) → (batch, seq, d_model)"""
        B, H, S, _ = x.shape
        x = x.transpose(1, 2).contiguous()      # → (B, S, heads, d_k)
        return x.view(B, S, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query  : (B, seq_q, d_model)
            key    : (B, seq_k, d_model)
            value  : (B, seq_k, d_model)
            mask   : optional attention mask

        Returns:
            output  : (B, seq_q, d_model)
            weights : (B, heads, seq_q, seq_k) — for visualisation
        """
        # Project and split into heads
        Q = self._split_heads(self.W_q(query))   # (B, H, seq_q, d_k)
        K = self._split_heads(self.W_k(key))     # (B, H, seq_k, d_k)
        V = self._split_heads(self.W_v(value))   # (B, H, seq_k, d_k)

        # Compute attention for all heads in parallel
        attended, weights = scaled_dot_product_attention(Q, K, V, mask)

        # Merge heads and apply output projection
        output = self.W_o(self._merge_heads(attended))
        return output, weights


# ---------------------------------------------------------------------------
# 3. Position-wise Feed-Forward Network
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    """
    Two-layer MLP applied identically to each position:
        FFN(x) = max(0, x·W1 + b1)·W2 + b2

    The inner dimension d_ff is typically 4× d_model.
    This is where the model stores factual knowledge and non-linear
    transformations that attention alone cannot express.

    Args:
        d_model : embedding dimension
        d_ff    : inner hidden dimension (default 4 × d_model)
        dropout : regularisation dropout rate
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),              # smooth alternative to ReLU
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 4. Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """
    Injects information about token position using fixed sinusoidal waves.

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Each dimension oscillates at a different frequency, giving the model a
    unique "fingerprint" for every (position, dimension) pair without any
    learned parameters.

    Args:
        d_model  : embedding dimension
        max_len  : maximum sequence length supported
        dropout  : regularisation dropout rate
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Build the encoding table once; register as buffer (not a parameter)
        pe = torch.zeros(max_len, d_model)                        # (L, D)
        positions = torch.arange(max_len).unsqueeze(1).float()    # (L, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(positions * div_term)            # even dims
        pe[:, 1::2] = torch.cos(positions * div_term)            # odd dims
        pe = pe.unsqueeze(0)                                      # (1, L, D)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to token embeddings."""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# 5. Transformer Encoder Block
# ---------------------------------------------------------------------------

class TransformerEncoderBlock(nn.Module):
    """
    One layer of the Transformer encoder:

        x = LayerNorm(x + MultiHeadAttention(x, x, x))
        x = LayerNorm(x + FeedForward(x))

    The residual connections ("+") allow gradients to flow directly back
    through the network, making deep stacks trainable.

    Args:
        d_model   : embedding dimension
        num_heads : number of attention heads
        d_ff      : feed-forward inner dimension
        dropout   : dropout probability
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ff        = FeedForward(d_model, d_ff, dropout)
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.drop1     = nn.Dropout(dropout)
        self.drop2     = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # --- Sub-layer 1: Self-Attention with residual + LayerNorm ---
        attn_out, attn_weights = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.drop1(attn_out))

        # --- Sub-layer 2: Feed-Forward with residual + LayerNorm ---
        x = self.norm2(x + self.drop2(self.ff(x)))

        return x, attn_weights


# ---------------------------------------------------------------------------
# 6. Transformer Encoder (full stack)
# ---------------------------------------------------------------------------

class TransformerEncoder(nn.Module):
    """
    Full Transformer Encoder: embedding → positional encoding → N× blocks.

    Args:
        vocab_size : size of the token vocabulary
        d_model    : embedding / hidden dimension
        num_heads  : attention heads per block
        num_layers : number of stacked encoder blocks
        d_ff       : feed-forward inner dimension
        max_len    : maximum sequence length
        dropout    : dropout probability
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int    = 128,
        num_heads: int  = 4,
        num_layers: int = 2,
        d_ff: int       = 512,
        max_len: int    = 256,
        dropout: float  = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)
        self.blocks    = nn.ModuleList(
            [
                TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        token_ids: torch.Tensor,         # (B, S)  — integer token indices
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Returns:
            hidden  : (B, S, d_model)   — contextualised representations
            weights : list of per-layer attention weight tensors
        """
        x = self.embedding(token_ids) * math.sqrt(self.embedding.embedding_dim)
        x = self.pos_enc(x)

        all_weights = []
        for block in self.blocks:
            x, w = block(x, mask)
            all_weights.append(w)

        return self.norm(x), all_weights


# ---------------------------------------------------------------------------
# 7. Causal (decoder-style) mask utility
# ---------------------------------------------------------------------------

def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Returns an upper-triangular boolean mask of shape (1, 1, seq_len, seq_len).
    True entries are positions that should be IGNORED (future tokens).

    Used in autoregressive generation so each position can only attend
    to itself and earlier positions.
    """
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    return mask.unsqueeze(0).unsqueeze(0)                # broadcast over batch/heads


# ---------------------------------------------------------------------------
# 8. NumPy reference implementation of scaled dot-product attention
# ---------------------------------------------------------------------------

import numpy as np

def numpy_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy implementation for educational reference.
    Inputs are 2-D arrays: (seq, d_k).
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T / math.sqrt(d_k)               # (seq_q, seq_k)
    # Numerically stable softmax
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ V                               # (seq_q, d_v)
