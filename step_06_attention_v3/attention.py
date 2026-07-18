"""Step 06 — Multi-head attention + causal mask, Ch3.3 + Ch3.4.

Two improvements:
1. Multi-head: split Q/K/V into H parallel heads, attend independently, concat.
   Different heads learn to attend to different things (e.g., one head tracks
   syntax, another tracks semantics).
2. Causal mask: prevent position t from attending to positions > t. Required
   for autoregressive (next-token-prediction) language modeling.

Run:
    python attention.py
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

D_MODEL = 32
N_HEADS = 4
WORDS = ["<BOS>", "The", "cat", "sat", "on", "the", "mat"]


class MultiHeadCausalAttention:
    def __init__(self, d_model: int, n_heads: int):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        torch.manual_seed(0)
        self.W_q = torch.randn(d_model, d_model)
        self.W_k = torch.randn(d_model, d_model)
        self.W_v = torch.randn(d_model, d_model)
        self.W_o = torch.randn(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (T, d_model)
        T = x.size(0)
        Q = (x @ self.W_q).view(T, self.n_heads, self.d_head).transpose(0, 1)  # (H, T, d_head)
        K = (x @ self.W_k).view(T, self.n_heads, self.d_head).transpose(0, 1)
        V = (x @ self.W_v).view(T, self.n_heads, self.d_head).transpose(0, 1)

        scores = (Q @ K.transpose(-1, -2)) / math.sqrt(self.d_head)  # (H, T, T)

        # Causal mask: block position t from attending to positions > t
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)  # (H, T, T)
        out = weights @ V  # (H, T, d_head)

        # Concat heads back and project
        out = out.transpose(0, 1).contiguous().view(T, self.d_model)
        return out @ self.W_o, weights


def plot_heads(weights: torch.Tensor, words: list[str], out_path: Path):
    H = weights.size(0)
    fig, axes = plt.subplots(1, H, figsize=(4 * H, 4))
    if H == 1:
        axes = [axes]
    for h in range(H):
        im = axes[h].imshow(weights[h].detach().numpy(), cmap="viridis", vmin=0, vmax=1)
        axes[h].set_xticks(range(len(words)))
        axes[h].set_yticks(range(len(words)))
        axes[h].set_xticklabels(words, rotation=45, ha="right")
        axes[h].set_yticklabels(words)
        axes[h].set_title(f"head {h}")
        for i in range(len(words)):
            for j in range(len(words)):
                axes[h].text(j, i, f"{weights[h, i, j].item():.2f}",
                             ha="center", va="center",
                             color="white" if weights[h, i, j].item() < 0.5 else "black",
                             fontsize=7)
    fig.suptitle("multi-head causal attention (lower-triangular pattern)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)


if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(len(WORDS), D_MODEL)

    attn = MultiHeadCausalAttention(D_MODEL, N_HEADS)
    out, weights = attn.forward(x)

    print(f"[step_06] input shape: {tuple(x.shape)}")
    print(f"[step_06] weights shape: {tuple(weights.shape)} (H, T, T)")
    print(f"[step_06] per-head attention to first query 'The' (col sums of row 1):")
    for h in range(N_HEADS):
        w = weights[h, 1]
        print(f"  head {h}: " + " ".join(f"{x:.2f}" for x in w.tolist()))
    print(f"\n[step_06] KEY: row sums per head should be ~1.0 (softmax)")
    print(f"[step_06] row sums (head 0): {weights[0].sum(-1).tolist()}")
    print(f"\n[step_06] CAUSAL CHECK: weight[i, j] should be 0 if j > i")
    print(f"[step_06]   e.g., weight[2, 5] = position 'cat' attending to 'the' should be 0: {weights[0, 2, 5].item():.4f}")
    print(f"[step_06]   weight[5, 2] = position 'the' attending to 'cat' (allowed): {weights[0, 5, 2].item():.4f}")

    plot_heads(weights, WORDS, Path(__file__).parent / "attention_v3.png")
    print(f"\n[step_06] saved heatmap to attention_v3.png (note lower-triangular structure)")
