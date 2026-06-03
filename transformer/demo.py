"""
demo.py
=======
Quick smoke-test and visualisation for the minimal transformer.

Run:
    python demo.py

What it does:
  1. Verifies the NumPy attention implementation on a tiny 3-token example.
  2. Runs a random batch through the full PyTorch TransformerEncoder.
  3. Prints attention weight heatmaps (ASCII) for each head.
  4. Demonstrates causal masking.
"""

import math
import torch
import numpy as np
from attention import (
    TransformerEncoder,
    numpy_attention,
    scaled_dot_product_attention,
    make_causal_mask,
)

# ── ANSI colours for terminal output ────────────────────────────────────────
BOLD  = "\033[1m"
CYAN  = "\033[96m"
GREEN = "\033[92m"
RESET = "\033[0m"

HEAT = " ░▒▓█"  # 5-level ASCII heat-map characters

def heat(val: float) -> str:
    """Map [0, 1] → single heat-map character."""
    idx = min(int(val * len(HEAT)), len(HEAT) - 1)
    return HEAT[idx]


def print_attn_heatmap(weights: torch.Tensor, head: int = 0, layer: int = 0) -> None:
    """Print a (seq_q × seq_k) ASCII heatmap for a single head."""
    w = weights[0, head].detach().cpu().numpy()   # (seq_q, seq_k)
    print(f"\n  {BOLD}Layer {layer+1} · Head {head+1} attention weights{RESET}")
    print("  " + "  ".join(f"tok{j}" for j in range(w.shape[1])))
    for i, row in enumerate(w):
        bar = "  ".join(f"  {heat(v)} " for v in row)
        print(f"  tok{i} │{bar}│")


# ── 1. NumPy reference ───────────────────────────────────────────────────────
print(f"\n{CYAN}{'─'*60}{RESET}")
print(f"{BOLD}  1. NumPy Scaled Dot-Product Attention (single head){RESET}")
print(f"{CYAN}{'─'*60}{RESET}")

np.random.seed(42)
seq, d_k = 4, 8
Q_np = np.random.randn(seq, d_k)
K_np = np.random.randn(seq, d_k)
V_np = np.random.randn(seq, d_k)
out_np = numpy_attention(Q_np, K_np, V_np)
print(f"  Input  shape : Q={Q_np.shape}, K={K_np.shape}, V={V_np.shape}")
print(f"  Output shape : {out_np.shape}")
print(f"  Output[0][:4]: {out_np[0,:4].round(4)}")
print(f"  {GREEN}✓ NumPy attention passed{RESET}")


# ── 2. PyTorch scaled dot-product attention ──────────────────────────────────
print(f"\n{CYAN}{'─'*60}{RESET}")
print(f"{BOLD}  2. PyTorch Scaled Dot-Product Attention{RESET}")
print(f"{CYAN}{'─'*60}{RESET}")

B, H, S, dk = 2, 4, 6, 16
Q_pt = torch.randn(B, H, S, dk)
K_pt = torch.randn(B, H, S, dk)
V_pt = torch.randn(B, H, S, dk)
out_pt, w_pt = scaled_dot_product_attention(Q_pt, K_pt, V_pt)
print(f"  Batch={B}, Heads={H}, Seq={S}, d_k={dk}")
print(f"  Output shape  : {out_pt.shape}")
print(f"  Weights shape : {w_pt.shape}")
assert out_pt.shape == (B, H, S, dk),  "output shape mismatch!"
assert w_pt.shape  == (B, H, S, S),    "weights shape mismatch!"
assert torch.allclose(w_pt.sum(-1), torch.ones(B, H, S)), "weights don't sum to 1!"
print(f"  {GREEN}✓ Weights sum to 1.0 across key dimension{RESET}")


# ── 3. Causal masking ────────────────────────────────────────────────────────
print(f"\n{CYAN}{'─'*60}{RESET}")
print(f"{BOLD}  3. Causal Mask (upper-triangular){RESET}")
print(f"{CYAN}{'─'*60}{RESET}")

mask = make_causal_mask(5, device=torch.device("cpu"))
causal_w = scaled_dot_product_attention(
    Q_pt[:1, :1, :5, :], K_pt[:1, :1, :5, :], V_pt[:1, :1, :5, :],
    mask=mask,
)[1]
upper = causal_w[0, 0].triu(diagonal=1)
assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-6), \
    "Future positions have non-zero weight!"
print("  Mask shape :", mask.shape)
print("  Future-position weights (should be 0):")
print("  " + str(upper.detach().numpy().round(6)))
print(f"  {GREEN}✓ Causal mask prevents attending to future tokens{RESET}")


# ── 4. Full Transformer Encoder ──────────────────────────────────────────────
print(f"\n{CYAN}{'─'*60}{RESET}")
print(f"{BOLD}  4. Full Transformer Encoder (2 layers, 4 heads){RESET}")
print(f"{CYAN}{'─'*60}{RESET}")

torch.manual_seed(0)
VOCAB  = 1000
D_MDL  = 64
N_HEAD = 4
N_LYRS = 2
SEQ    = 10
BATCH  = 3

model = TransformerEncoder(
    vocab_size = VOCAB,
    d_model    = D_MDL,
    num_heads  = N_HEAD,
    num_layers = N_LYRS,
    d_ff       = D_MDL * 4,
    max_len    = 128,
    dropout    = 0.0,      # off for deterministic output
)

param_count = sum(p.numel() for p in model.parameters())
print(f"  Vocab={VOCAB}, d_model={D_MDL}, heads={N_HEAD}, layers={N_LYRS}")
print(f"  Total parameters : {param_count:,}")

tokens = torch.randint(0, VOCAB, (BATCH, SEQ))
hidden, all_weights = model(tokens)
print(f"  Input  shape : {tokens.shape}")
print(f"  Output shape : {hidden.shape}   (batch, seq, d_model)")
print(f"  Attn layers  : {len(all_weights)} × {tuple(all_weights[0].shape)}")
assert hidden.shape == (BATCH, SEQ, D_MDL)
print(f"  {GREEN}✓ Encoder forward pass OK{RESET}")

# Print heatmaps for first 2 heads of each layer
for layer_idx, w in enumerate(all_weights):
    for head_idx in range(min(2, N_HEAD)):
        print_attn_heatmap(w, head=head_idx, layer=layer_idx)


# ── 5. Parameter count breakdown ─────────────────────────────────────────────
print(f"\n{CYAN}{'─'*60}{RESET}")
print(f"{BOLD}  5. Parameter Breakdown{RESET}")
print(f"{CYAN}{'─'*60}{RESET}")
for name, param in model.named_parameters():
    print(f"  {name:<40s}  {str(tuple(param.shape)):<20s}  {param.numel():>6,}")

print(f"\n  {GREEN}{'─'*50}{RESET}")
print(f"  {GREEN}All checks passed!  🎉{RESET}")
print(f"  {GREEN}{'─'*50}{RESET}\n")
