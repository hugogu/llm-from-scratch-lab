"""Step 05 — Scaled dot-product attention, Ch3.2.

Adds two critical fixes to step 04:
1. Scale scores by 1/sqrt(d_k)  (prevents softmax saturation)
2. Softmax to get a proper probability distribution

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

D_MODEL = 16
WORDS = ["The", "cat", "sat", "on", "the", "mat", "and", "slept"]


class ScaledDotProductAttention:
    def __init__(self, d_model: int):
        torch.manual_seed(0)
        self.W_q = torch.randn(d_model, d_model)
        self.W_k = torch.randn(d_model, d_model)
        self.W_v = torch.randn(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v
        d_k = Q.size(-1)
        scores = (Q @ K.T) / math.sqrt(d_k)
        weights = F.softmax(scores, dim=-1)
        return weights @ V, weights


def plot_attention(weights: torch.Tensor, words: list[str], out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(weights.detach().numpy(), cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(words)))
    ax.set_yticks(range(len(words)))
    ax.set_xticklabels(words, rotation=45, ha="right")
    ax.set_yticklabels(words)
    ax.set_xlabel("Key (attended-to)")
    ax.set_ylabel("Query (from)")
    for i in range(len(words)):
        for j in range(len(words)):
            ax.text(j, i, f"{weights[i, j].item():.2f}", ha="center", va="center",
                    color="white" if weights[i, j].item() < 0.5 else "black", fontsize=8)
    plt.colorbar(im)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)


if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(len(WORDS), D_MODEL)

    attn = ScaledDotProductAttention(D_MODEL)
    out, weights = attn.forward(x)
    print(f"[step_05] input shape: {tuple(x.shape)}")
    print(f"[step_05] weights shape: {tuple(weights.shape)} (now a proper probability dist)")
    print(f"[step_05] row sums (should all = 1.0): {weights.sum(-1).tolist()}")
    print(f"\n[step_05] attention weights:")
    for i, q in enumerate(WORDS):
        row_str = " ".join(f"{weights[i, j].item():.2f}" for j in range(len(WORDS)))
        print(f"  {q:8s} -> [{row_str}]")

    plot_attention(weights, WORDS, Path(__file__).parent / "attention_v2.png",
                    "scaled dot-product attention (softmax)")
    print(f"\n[step_05] saved heatmap to attention_v2.png")

    # Demonstration of WHY scaling matters: bigger d_k -> sharper softmax
    print("\n[step_05] WHY SCALING MATTERS (with d_k=64, no scaling, large values):")
    torch.manual_seed(1)
    d_big = 64
    W_q = torch.randn(d_big, d_big)
    W_k = torch.randn(d_big, d_big)
    Q = x[:, :d_big] @ W_q if x.size(1) >= d_big else torch.randn(len(WORDS), d_big) @ W_q
    K = x[:, :d_big] @ W_k if x.size(1) >= d_big else torch.randn(len(WORDS), d_big) @ W_k
    raw_scores = Q @ K.T
    unscaled_weights = F.softmax(raw_scores, dim=-1)
    scaled_weights = F.softmax(raw_scores / math.sqrt(d_big), dim=-1)
    print(f"  max raw score: {raw_scores.max().item():.1f}")
    print(f"  unscaled weights max: {unscaled_weights.max().item():.4f}  <- close to 1 (softmax saturated)")
    print(f"  scaled weights max:   {scaled_weights.max().item():.4f}  <- softer distribution, more useful gradients")
